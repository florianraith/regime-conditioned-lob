"""Empirical market-impact curves from real Eurex FESX 2 s snapshots and trade tables.

Measures average post-trade mid-price move conditioned on signed trade volume on the 2 s grid:
  I_h(bucket) = E[ sign(Q_k) * (m_{k+h} - m_{k-1}) | |Q_k| in bucket ]
for horizons h = 0, 2, 6, 10, 30, 60 s (0, 1, 3, 5, 15, 30 steps), with whole-day block bootstrap
95% confidence intervals, buy/sell breakdown, opposite-side L1-5 depth terciles, aggressiveness
(|Q| / opposite L1 queue >= 1 vs < 0.25), intraday buckets, log-log concavity fits, and an
optional finer-timing trade-level check from `trades/YYYYMMDD.parquet`.

Outputs (under `cfg.OUT_DIR / "impact"` by default):
  - `empirical_{period}.parquet`  per-event table for test (June) and stress (April)
  - `empirical_{period}.json`     bucketed summaries, CIs, breakdowns, concavity fits

CLI:
  uv run python -m lobgen.lobgan.impact_empirical
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS, sample_window_ns
from lobgen.common.context import mid_price
from lobgen.lobgan.inject import (
    EMPIRICAL_SIZE_BUCKETS,
    EXTRAPOLATION_MIN_Q,
    IMPACT_HORIZONS_S,
    IMPACT_HORIZON_STEPS_2S,
    MIN_VALIDATED_REAL_EVENTS,
    TOD_BUCKETS_LOCAL,
    local_hours_frankfurt,
    tod_bucket_labels,
)

IMPACT_COLS: tuple[str, ...] = tuple(f"impact_{h}s" for h in IMPACT_HORIZONS_S)


def _assign_bucket(abs_q: np.ndarray) -> np.ndarray:
    labels = np.empty(len(abs_q), dtype=object)
    for label, lo, hi in EMPIRICAL_SIZE_BUCKETS:
        if hi is None:
            mask = abs_q >= lo
        else:
            mask = (abs_q >= lo) & (abs_q <= hi)
        labels[mask] = label
    return labels


def day_bootstrap_means(
    values: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and 95% percentile CI across horizons using whole-day block bootstrap.

    Args:
        values:    (N, H) float64 impact matrix for a subset of events.
        day_codes: (N,) int64 day index in [0, n_days - 1].
        n_days:    total number of trading days in the period.

    Returns (mean, ci_low, ci_high), each of shape (H,).
    """
    h = values.shape[1]
    if len(values) == 0:
        nan = np.full(h, np.nan, dtype=np.float64)
        return nan, nan.copy(), nan.copy()

    point_mean = values.mean(axis=0)
    if n_days <= 1 or n_boot <= 0:
        return point_mean, point_mean.copy(), point_mean.copy()

    # Pre-aggregate counts and horizon sums per day so bootstrapping 1,000 draws is O(n_boot * D * H).
    day_counts = np.bincount(day_codes, minlength=n_days).astype(np.float64)
    day_sums = np.zeros((n_days, h), dtype=np.float64)
    for j in range(h):
        day_sums[:, j] = np.bincount(day_codes, weights=values[:, j], minlength=n_days)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    # Convert sampled day indices to multiplicity weights of shape (n_boot, n_days).
    weights = np.zeros((n_boot, n_days), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_days)
    np.add.at(weights, (rows, draws.ravel()), 1.0)

    boot_counts = weights @ day_counts  # (n_boot,)
    boot_sums = weights @ day_sums  # (n_boot, H)
    valid = boot_counts > 0
    if not np.any(valid):
        return point_mean, point_mean.copy(), point_mean.copy()
    boot_means = boot_sums[valid] / boot_counts[valid, None]
    ci_low = np.percentile(boot_means, 2.5, axis=0)
    ci_high = np.percentile(boot_means, 97.5, axis=0)
    return point_mean, ci_low, ci_high


def fit_loglog_concavity(
    q_vals: np.ndarray,
    impact_vals: np.ndarray,
) -> tuple[float, float, float, int]:
    """OLS log-log fit log(I) = log(kappa) + delta * log(q) over positive (q, I) pairs.

    Returns (delta, kappa, r2, n_used). Returns NaNs if fewer than 2 positive pairs exist.
    """
    q = np.asarray(q_vals, dtype=np.float64)
    y = np.asarray(impact_vals, dtype=np.float64)
    ok = np.isfinite(q) & np.isfinite(y) & (q > 0.0) & (y > 0.0)
    n_used = int(np.sum(ok))
    if n_used < 2:
        return float("nan"), float("nan"), float("nan"), n_used
    lx = np.log(q[ok])
    ly = np.log(y[ok])
    if np.std(lx) < 1e-12:
        return float("nan"), float("nan"), float("nan"), n_used
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = intercept + slope * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return float(slope), float(np.exp(intercept)), float(r2), n_used


def _day_bootstrap_concavity(
    events: pd.DataFrame,
    n_days: int,
    *,
    min_events: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit I_h ~ kappa * q^delta across size buckets per horizon with day-block bootstrap CI."""
    bucket_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    # Pre-aggregate per-day counts, sum(abs_q), and sum(impact_h) for each eligible bucket.
    for label, lo, _ in EMPIRICAL_SIZE_BUCKETS:
        sub = events[events["bucket"] == label]
        if len(sub) < min_events:
            continue
        dc = sub["day_code"].to_numpy(dtype=np.int64)
        vals = sub[list(IMPACT_COLS)].to_numpy(dtype=np.float64)
        aq = sub["abs_q"].to_numpy(dtype=np.float64)
        d_cnt = np.bincount(dc, minlength=n_days).astype(np.float64)
        d_qsum = np.bincount(dc, weights=aq, minlength=n_days)
        d_isum = np.column_stack([np.bincount(dc, weights=vals[:, j], minlength=n_days) for j in range(len(IMPACT_COLS))])
        bucket_specs.append((label, d_cnt, d_qsum, d_isum))

    n_b = len(bucket_specs)
    out: dict[str, Any] = {
        "min_events": int(min_events),
        "buckets_used": [b[0] for b in bucket_specs],
        "by_horizon": {},
    }
    if n_b < 2:
        for h_s in IMPACT_HORIZONS_S:
            out["by_horizon"][f"{h_s}s"] = {
                "delta": None,
                "ci_low": None,
                "ci_high": None,
                "kappa": None,
                "r2": None,
                "n_points": 0,
            }
        return out

    # Point estimates
    q_point = np.array([b[2].sum() / b[1].sum() for b in bucket_specs], dtype=np.float64)
    i_point = np.array([b[3].sum(axis=0) / b[1].sum() for b in bucket_specs], dtype=np.float64)  # (B, H)

    # Pre-generate day multiplicity weights (n_boot, n_days)
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, n_days), dtype=np.float64)
    if n_days > 1 and n_boot > 0:
        draws = rng.integers(0, n_days, size=(n_boot, n_days))
        rows = np.repeat(np.arange(n_boot), n_days)
        np.add.at(weights, (rows, draws.ravel()), 1.0)

    for j, h_s in enumerate(IMPACT_HORIZONS_S):
        delta, kappa, r2, n_used = fit_loglog_concavity(q_point, i_point[:, j])
        ci_lo, ci_hi = delta, delta
        if n_days > 1 and n_boot > 0 and np.isfinite(delta):
            boot_deltas: list[float] = []
            # Compute bootstrapped (q, I_h) across buckets in vectorised form.
            q_mat = np.full((n_boot, n_b), np.nan, dtype=np.float64)
            i_mat = np.full((n_boot, n_b), np.nan, dtype=np.float64)
            for bi, (_, d_cnt, d_qsum, d_isum) in enumerate(bucket_specs):
                bc = weights @ d_cnt
                ok = bc > 0
                q_mat[ok, bi] = (weights[ok] @ d_qsum) / bc[ok]
                i_mat[ok, bi] = (weights[ok] @ d_isum[:, j]) / bc[ok]
            for draw_i in range(n_boot):
                d_val, _, _, _ = fit_loglog_concavity(q_mat[draw_i], i_mat[draw_i])
                if np.isfinite(d_val):
                    boot_deltas.append(d_val)
            if boot_deltas:
                ci_lo = float(np.percentile(boot_deltas, 2.5))
                ci_hi = float(np.percentile(boot_deltas, 97.5))

        out["by_horizon"][f"{h_s}s"] = {
            "delta": None if not np.isfinite(delta) else float(delta),
            "ci_low": None if not np.isfinite(ci_lo) else float(ci_lo),
            "ci_high": None if not np.isfinite(ci_hi) else float(ci_hi),
            "kappa": None if not np.isfinite(kappa) else float(kappa),
            "r2": None if not np.isfinite(r2) else float(r2),
            "n_points": int(n_used),
        }
    return out


def _summarize_group(
    sub: pd.DataFrame,
    n_days: int,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute event count, mean/median |Q|, horizon means and day-bootstrap 95% CIs for a subset."""
    n = int(len(sub))
    if n == 0:
        return {
            "n_events": 0,
            "mean_abs_q": None,
            "median_abs_q": None,
            "horizons": {f"{h}s": {"mean": None, "ci_low": None, "ci_high": None} for h in IMPACT_HORIZONS_S},
            "decay_60_over_0": None,
        }
    vals = sub[list(IMPACT_COLS)].to_numpy(dtype=np.float64)
    dc = sub["day_code"].to_numpy(dtype=np.int64)
    mean, lo, hi = day_bootstrap_means(vals, dc, n_days, n_boot=n_boot, seed=seed)
    horizons = {
        f"{h}s": {
            "mean": float(mean[j]),
            "ci_low": float(lo[j]),
            "ci_high": float(hi[j]),
        }
        for j, h in enumerate(IMPACT_HORIZONS_S)
    }
    i0 = float(mean[0])
    i60 = float(mean[-1])
    decay = float(i60 / i0) if abs(i0) > 1e-9 else None
    return {
        "n_events": n,
        "mean_abs_q": float(sub["abs_q"].mean()),
        "median_abs_q": float(sub["abs_q"].median()),
        "horizons": horizons,
        "decay_60_over_0": decay,
    }


def extract_day_empirical_events(
    fesx: pd.DataFrame,
    day: date,
    day_code: int,
    *,
    horizons_steps: tuple[int, ...] = IMPACT_HORIZON_STEPS_2S,
) -> pd.DataFrame:
    """Extract all valid signed-volume trade events inside 07:30-15:00 UTC on one 2 s day."""
    t_all = fesx["t_ns"].to_numpy(dtype=np.int64)
    s0, s1 = sample_window_ns(day)
    in_s = (t_all > s0) & (t_all <= s1)
    df = fesx.loc[in_s].reset_index(drop=True)
    n = len(df)
    max_h = max(horizons_steps)
    if n <= max_h + 1:
        return pd.DataFrame()

    mid = mid_price(df)
    sv = df["signed_vol"].to_numpy(dtype=np.int64)
    t_ns = df["t_ns"].to_numpy(dtype=np.int64)

    # Event step k must keep both m_{k-1} and m_{k + max_h} inside the sample window.
    valid_k = np.arange(1, n - max_h, dtype=np.int64)
    ev_k = valid_k[sv[valid_k] != 0]
    if len(ev_k) == 0:
        return pd.DataFrame()

    q_signed = sv[ev_k]
    sign = np.where(q_signed > 0, 1, -1).astype(np.int8)
    abs_q = np.abs(q_signed).astype(np.int64)

    # Pre-event book at k - 1 matches m_{k-1} and avoids post-trade queue depletion bias.
    prev_k = ev_k - 1
    ask_v1 = df["ask_vol_1"].to_numpy(dtype=np.int64)[prev_k]
    bid_v1 = df["bid_vol_1"].to_numpy(dtype=np.int64)[prev_k]
    ask_l5 = sum(df[f"ask_vol_{lvl}"].to_numpy(dtype=np.int64)[prev_k] for lvl in range(1, 6))
    bid_l5 = sum(df[f"bid_vol_{lvl}"].to_numpy(dtype=np.int64)[prev_k] for lvl in range(1, 6))
    spread_before = (
        df["ask_price_1"].to_numpy(dtype=np.int64)[prev_k] - df["bid_price_1"].to_numpy(dtype=np.int64)[prev_k]
    )

    opp_l1 = np.where(sign > 0, ask_v1, bid_v1)
    opp_l5 = np.where(sign > 0, ask_l5, bid_l5)
    aggr_ratio = abs_q / np.maximum(opp_l1, 1).astype(np.float64)
    aggr_group = np.where(
        aggr_ratio >= 1.0,
        "aggressive",
        np.where(aggr_ratio < 0.25, "passive", "intermediate"),
    )

    dst_flag = np.full(len(ev_k), 1.0 if day >= cfg.DST_START else 0.0, dtype=np.float64)
    loc_hrs = local_hours_frankfurt(t_ns[ev_k], dst_flag)
    tod_lbl = tod_bucket_labels(loc_hrs)

    data: dict[str, Any] = {
        "day": np.full(len(ev_k), day.isoformat(), dtype=object),
        "day_code": np.full(len(ev_k), day_code, dtype=np.int64),
        "step_idx": ev_k,
        "t_ns": t_ns[ev_k],
        "local_hour": loc_hrs.astype(np.float32),
        "tod_bucket": tod_lbl,
        "side": sign,
        "signed_vol": q_signed.astype(np.int64),
        "abs_q": abs_q,
        "bucket": _assign_bucket(abs_q),
        "spread_before": spread_before.astype(np.int32),
        "opp_l1_vol": opp_l1.astype(np.int64),
        "opp_depth_l5": opp_l5.astype(np.int64),
        "aggr_ratio": aggr_ratio.astype(np.float64),
        "aggr_group": aggr_group,
    }
    mid_prev = mid[prev_k]
    for h_s, h_st in zip(IMPACT_HORIZONS_S, horizons_steps):
        data[f"impact_{h_s}s"] = sign.astype(np.float64) * (mid[ev_k + h_st] - mid_prev)

    return pd.DataFrame(data)


def compute_trade_level_check(
    days: list[date],
    *,
    n_boot: int = 500,
    seed: int = 100,
) -> dict[str, Any] | None:
    """Optional finer-timing check using `trades/YYYYMMDD.parquet` and 0.5 s mid snapshots."""
    frames: list[pd.DataFrame] = []
    max_h_ns = int(max(IMPACT_HORIZONS_S) * NS)
    for di, day in enumerate(days):
        trd_path = cfg.OUT_DIR / "trades" / f"{day:%Y%m%d}.parquet"
        snap_path = cfg.snapshot_path("fesx", "0p5s", day)
        if not trd_path.is_file() or not snap_path.is_file():
            continue
        trd = pd.read_parquet(trd_path)
        snap = pd.read_parquet(snap_path, columns=["t_ns", "ask_price_1", "bid_price_1"])
        s0, s1 = sample_window_ns(day)
        t_trd = trd["t_ns"].to_numpy(dtype=np.int64)
        sign = trd["sign"].to_numpy(dtype=np.int8)
        vol = trd["trade_volume"].to_numpy(dtype=np.int64)
        keep = (sign != 0) & (vol > 0) & (t_trd > s0) & (t_trd <= s1 - max_h_ns)
        if not np.any(keep):
            continue
        sub = trd.loc[keep]
        t_ev = sub["t_ns"].to_numpy(dtype=np.int64)
        s_ev = sub["sign"].to_numpy(dtype=np.int8)
        v_ev = sub["trade_volume"].to_numpy(dtype=np.int64)
        mid_before = 0.5 * (
            sub["ask_price_1"].to_numpy(dtype=np.float64) + sub["bid_price_1"].to_numpy(dtype=np.float64)
        )

        grid_t = snap["t_ns"].to_numpy(dtype=np.int64)
        grid_mid = mid_price(snap)
        rec: dict[str, Any] = {
            "day_code": np.full(len(t_ev), di, dtype=np.int64),
            "abs_q": v_ev,
            "bucket": _assign_bucket(v_ev),
        }
        for h_s in IMPACT_HORIZONS_S:
            target_t = t_ev + int(h_s * NS)
            idx = np.clip(np.searchsorted(grid_t, target_t, side="left"), 0, len(grid_mid) - 1)
            rec[f"impact_{h_s}s"] = s_ev.astype(np.float64) * (grid_mid[idx] - mid_before)
        frames.append(pd.DataFrame(rec))

    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    n_days = len(days)
    buckets_out: dict[str, Any] = {}
    for bi, (label, lo, hi) in enumerate(EMPIRICAL_SIZE_BUCKETS):
        sub = df[df["bucket"] == label]
        entry = _summarize_group(sub, n_days, n_boot=n_boot, seed=seed + bi)
        entry["q_min"] = lo
        entry["q_max"] = hi
        buckets_out[label] = entry
    return {
        "n_events_total": int(len(df)),
        "by_bucket": buckets_out,
    }


def compute_empirical_impact(
    days: list[date],
    *,
    period: str,
    res: str = "2s",
    n_boot: int = 1000,
    seed: int = 0,
    include_trade_level: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute empirical 2 s market-impact events and full summary dict for `days`."""
    if res != "2s":
        raise ValueError(f"empirical impact is defined on the 2s grid, got {res!r}")
    if not days:
        raise ValueError("days list is empty")

    t0 = time.perf_counter()
    day_frames: list[pd.DataFrame] = []
    for di, day in enumerate(days):
        snap = pd.read_parquet(cfg.snapshot_path("fesx", res, day))
        ev = extract_day_empirical_events(snap, day, di)
        if len(ev) > 0:
            day_frames.append(ev)

    if not day_frames:
        raise ValueError(f"no signed_vol != 0 events found for period={period}")

    events = pd.concat(day_frames, ignore_index=True)
    n_days = len(days)

    # Assign period-wide depth terciles on pre-event opposite-side L1-5 depth.
    d_q33, d_q67 = np.percentile(events["opp_depth_l5"].to_numpy(dtype=np.float64), [100.0 / 3.0, 200.0 / 3.0])
    depth_vals = events["opp_depth_l5"].to_numpy(dtype=np.float64)
    events["depth_tercile"] = np.where(
        depth_vals <= d_q33,
        "shallow",
        np.where(depth_vals <= d_q67, "medium", "deep"),
    )

    by_bucket: dict[str, Any] = {}
    by_side_bucket: dict[str, dict[str, Any]] = {"buy": {}, "sell": {}}
    by_depth_bucket: dict[str, dict[str, Any]] = {"shallow": {}, "medium": {}, "deep": {}}
    by_aggr_bucket: dict[str, dict[str, Any]] = {"aggressive": {}, "passive": {}}

    for bi, (label, lo, hi) in enumerate(EMPIRICAL_SIZE_BUCKETS):
        sub = events[events["bucket"] == label]
        entry = _summarize_group(sub, n_days, n_boot=n_boot, seed=seed + 10 + bi)
        n_ev = entry["n_events"]
        entry["q_min"] = lo
        entry["q_max"] = hi
        entry["extrapolation"] = bool(lo >= EXTRAPOLATION_MIN_Q or n_ev < MIN_VALIDATED_REAL_EVENTS)
        entry["validated"] = bool(n_ev >= MIN_VALIDATED_REAL_EVENTS and lo < EXTRAPOLATION_MIN_Q)
        by_bucket[label] = entry

        for side_name, side_val in (("buy", 1), ("sell", -1)):
            by_side_bucket[side_name][label] = _summarize_group(
                sub[sub["side"] == side_val],
                n_days,
                n_boot=n_boot,
                seed=seed + 100 + bi * 2 + (0 if side_val == 1 else 1),
            )
        for ti, terc in enumerate(("shallow", "medium", "deep")):
            by_depth_bucket[terc][label] = _summarize_group(
                sub[sub["depth_tercile"] == terc],
                n_days,
                n_boot=n_boot,
                seed=seed + 200 + bi * 3 + ti,
            )
        for ai, grp in enumerate(("aggressive", "passive")):
            by_aggr_bucket[grp][label] = _summarize_group(
                sub[sub["aggr_group"] == grp],
                n_days,
                n_boot=n_boot,
                seed=seed + 300 + bi * 2 + ai,
            )

    overall = _summarize_group(events, n_days, n_boot=n_boot, seed=seed + 1)
    by_side = {
        "buy": _summarize_group(events[events["side"] == 1], n_days, n_boot=n_boot, seed=seed + 2),
        "sell": _summarize_group(events[events["side"] == -1], n_days, n_boot=n_boot, seed=seed + 3),
    }
    by_depth = {
        terc: _summarize_group(events[events["depth_tercile"] == terc], n_days, n_boot=n_boot, seed=seed + 400 + ti)
        for ti, terc in enumerate(("shallow", "medium", "deep"))
    }
    by_aggressiveness = {
        grp: _summarize_group(events[events["aggr_group"] == grp], n_days, n_boot=n_boot, seed=seed + 500 + ai)
        for ai, grp in enumerate(("aggressive", "passive", "intermediate"))
    }
    by_tod = {
        name: _summarize_group(events[events["tod_bucket"] == name], n_days, n_boot=n_boot, seed=seed + 600 + ti)
        for ti, (name, _, _) in enumerate(TOD_BUCKETS_LOCAL)
    }

    concavity_validated = _day_bootstrap_concavity(
        events, n_days, min_events=MIN_VALIDATED_REAL_EVENTS, n_boot=n_boot, seed=seed + 700
    )
    concavity_all = _day_bootstrap_concavity(events, n_days, min_events=1, n_boot=n_boot, seed=seed + 800)

    trade_level = compute_trade_level_check(days, n_boot=min(n_boot, 500), seed=seed + 900) if include_trade_level else None

    summary: dict[str, Any] = {
        "period": period,
        "res": res,
        "n_days": n_days,
        "days": [d.isoformat() for d in days],
        "n_events_total": int(len(events)),
        "horizons_s": list(IMPACT_HORIZONS_S),
        "horizons_steps": list(IMPACT_HORIZON_STEPS_2S),
        "n_boot": int(n_boot),
        "depth_tercile_edges_l5": [float(d_q33), float(d_q67)],
        "overall": overall,
        "by_bucket": by_bucket,
        "by_side": by_side,
        "by_side_bucket": by_side_bucket,
        "by_depth_tercile": by_depth,
        "by_depth_bucket": by_depth_bucket,
        "by_aggressiveness": by_aggressiveness,
        "by_aggr_bucket": by_aggr_bucket,
        "by_tod": by_tod,
        "concavity_validated": concavity_validated,
        "concavity_all": concavity_all,
        "trade_level": trade_level,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return events, summary


def save_empirical_impact(
    events: pd.DataFrame,
    summary: dict[str, Any],
    out_dir: Path,
    period: str,
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"empirical_{period}.parquet"
    js_path = out_dir / f"empirical_{period}.json"
    events.to_parquet(pq_path, index=False)
    js_path.write_text(json.dumps(summary, indent=2) + "\n")
    return pq_path, js_path


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute empirical 2 s FESX market-impact curves.")
    ap.add_argument("--split", default="A")
    ap.add_argument("--periods", nargs="+", default=["test", "stress"], choices=("test", "stress"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-trade-level", action="store_true", help="Skip optional trade-level check.")
    ap.add_argument("--out-dir", type=Path, default=cfg.OUT_DIR / "impact")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    universe = cfg.available_days()
    sp = cfg.split_days(args.split, universe)
    for period in args.periods:
        days = sp[period]
        print(f"[empirical] period={period} ({len(days)} days)...", flush=True)
        events, summary = compute_empirical_impact(
            days,
            period=period,
            n_boot=args.n_boot,
            seed=args.seed,
            include_trade_level=not args.no_trade_level,
        )
        pq_path, js_path = save_empirical_impact(events, summary, args.out_dir, period)
        print(
            f"[empirical] {period}: {summary['n_events_total']:,} events in {summary['elapsed_s']}s -> "
            f"{pq_path.name}, {js_path.name}",
            flush=True,
        )
        for label, row in summary["by_bucket"].items():
            h0 = row["horizons"]["0s"]["mean"]
            h60 = row["horizons"]["60s"]["mean"]
            tag = " [extrap]" if row["extrapolation"] else ""
            if h0 is not None and h60 is not None:
                print(
                    f"  bucket {label:<7} n={row['n_events']:>7,} | I_0={h0:+.4f} | I_60={h60:+.4f}{tag}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
