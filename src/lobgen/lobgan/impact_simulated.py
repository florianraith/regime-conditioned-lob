"""Counterfactual simulated market-impact rollouts with common random numbers (CRN).

For each start book in June test and April stress, injects a buy (+1) or sell (-1) market order of
size q lots and compares 60 s autoregressive rollouts against an identical baseline rollout using
the exact same noise seed and batch layout. Also supports the book-only injection variant (flow
vector F left untouched) to measure how much of the model's post-trade reaction comes from book
state versus order-flow conditioning.

Saves atomically after every (side, q) order so long GPU jobs can be run detached and resumed
cleanly if interrupted.

Outputs (under `cfg.OUT_DIR / "impact"` by default):
  - `simulated_{run}_{period}.parquet` and `.json`           (full injection)
  - `simulated_{run}_{period}_bookonly.parquet` and `.json`  (book-only variant)

CLI:
  uv run python -m lobgen.lobgan.impact_simulated --periods test stress --variants full book_only
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.common.transforms import (
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_SPREAD,
)
from lobgen.lobgan.dataset import DayArrays, load_day_arrays
from lobgen.lobgan.discriminator_test import discover_main_runs
from lobgen.lobgan.evaluate import load_ema_checkpoint
from lobgen.lobgan.impact_empirical import IMPACT_COLS, fit_loglog_concavity
from lobgen.lobgan.inject import (
    EXTRAPOLATION_MIN_Q,
    IMPACT_HORIZONS_S,
    IMPACT_HORIZON_STEPS_2S,
    SIM_ORDER_SIZES,
    TOD_BUCKETS_LOCAL,
    TrainBookReference,
    extract_start_raw_steps,
    inject_starts,
    local_hours_frankfurt,
    tod_bucket_labels,
)
from lobgen.lobgan.model import make_gan_step_sampler
from lobgen.lobgan.simulate import RolloutStarts, run_rollouts, sample_rollout_starts

HORIZON_STEPS_MAX = max(IMPACT_HORIZON_STEPS_2S)  # 30 steps = 60 s at 2 s
REP_SAMPLE_PATHS = 20


def start_bootstrap_means(
    values: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and 95% percentile bootstrap CI resampling rows (starts) with replacement.

    Args:
        values: (M, H) float64 array.

    Returns (mean, ci_low, ci_high), each of shape (H,).
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    m, h = arr.shape
    if m == 0:
        nan = np.full(h, np.nan, dtype=np.float64)
        return nan, nan.copy(), nan.copy()
    mean = arr.mean(axis=0)
    if m <= 1 or n_boot <= 0:
        return mean, mean.copy(), mean.copy()

    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_boot, h), dtype=np.float64)
    # Chunk bootstrap draws to keep peak memory small even for large M.
    chunk = 100
    for b0 in range(0, n_boot, chunk):
        b1 = min(b0 + chunk, n_boot)
        idx = rng.integers(0, m, size=(b1 - b0, m))
        boot_means[b0:b1] = arr[idx].mean(axis=1)
    ci_low = np.percentile(boot_means, 2.5, axis=0)
    ci_high = np.percentile(boot_means, 97.5, axis=0)
    return mean, ci_low, ci_high


def _summarize_impact_subset(
    sub: pd.DataFrame,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize per-start impacts (mean, 95% start-bootstrap CI, decay, count)."""
    n = int(len(sub))
    if n == 0:
        return {
            "n_rows": 0,
            "horizons": {f"{h}s": {"mean": None, "ci_low": None, "ci_high": None} for h in IMPACT_HORIZONS_S},
            "decay_60_over_0": None,
        }
    vals = sub[list(IMPACT_COLS)].to_numpy(dtype=np.float64)
    mean, lo, hi = start_bootstrap_means(vals, n_boot=n_boot, seed=seed)
    horizons = {
        f"{h}s": {"mean": float(mean[j]), "ci_low": float(lo[j]), "ci_high": float(hi[j])}
        for j, h in enumerate(IMPACT_HORIZONS_S)
    }
    i0 = float(mean[0])
    i60 = float(mean[-1])
    decay = float(i60 / i0) if abs(i0) > 1e-9 else None
    return {
        "n_rows": n,
        "horizons": horizons,
        "decay_60_over_0": decay,
    }


def compute_simulated_concavity(
    df: pd.DataFrame,
    sizes: tuple[int, ...] | list[int],
    *,
    max_q: int | None = None,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit I_h(q) ~ kappa * q^delta per horizon with start-clustered bootstrap 95% CIs.

    Bootstrapping resamples start indices simultaneously across all order sizes q so cross-q
    correlation from common start books is preserved.
    """
    use_sizes = [int(q) for q in sizes if max_q is None or int(q) <= max_q]
    start_ids = np.sort(df["start_idx"].unique())
    m = len(start_ids)
    n_q = len(use_sizes)
    h_len = len(IMPACT_HORIZONS_S)

    out: dict[str, Any] = {"sizes_used": use_sizes, "max_q": max_q, "by_horizon": {}}
    if m == 0 or n_q < 2:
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

    # Average buy & sell per (start_idx, q) -> tensor of shape (M, n_q, H).
    pivot = df[df["q"].isin(use_sizes)].groupby(["start_idx", "q"], sort=True)[list(IMPACT_COLS)].mean()
    mat = np.full((m, n_q, h_len), np.nan, dtype=np.float64)
    id_to_row = {int(sid): i for i, sid in enumerate(start_ids)}
    q_to_col = {int(q): qi for qi, q in enumerate(use_sizes)}
    for (sid, q_val), row_vals in pivot.iterrows():
        mat[id_to_row[int(sid)], q_to_col[int(q_val)], :] = row_vals.to_numpy(dtype=np.float64)

    q_arr = np.asarray(use_sizes, dtype=np.float64)
    point_means = np.nanmean(mat, axis=0)  # (n_q, H)

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, m, size=(n_boot, m)) if (m > 1 and n_boot > 0) else None

    for j, h_s in enumerate(IMPACT_HORIZONS_S):
        delta, kappa, r2, n_used = fit_loglog_concavity(q_arr, point_means[:, j])
        ci_lo, ci_hi = delta, delta
        if boot_indices is not None and np.isfinite(delta):
            boot_deltas: list[float] = []
            slice_h = mat[:, :, j]  # (M, n_q)
            for b in range(n_boot):
                b_mean = np.nanmean(slice_h[boot_indices[b]], axis=0)
                d_b, _, _, _ = fit_loglog_concavity(q_arr, b_mean)
                if np.isfinite(d_b):
                    boot_deltas.append(d_b)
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


def _build_start_metadata(starts: RolloutStarts, day_arrays: list[DayArrays], raw_steps: np.ndarray) -> dict[str, Any]:
    """Precompute per-start book and context attributes shared across all injected orders."""
    m = len(starts.init_mid)
    day_strs = np.array([day_arrays[int(di)].day.isoformat() for di in starts.day_indices], dtype=object)
    dst_flags = np.array(
        [1.0 if day_arrays[int(di)].day >= cfg.DST_START else 0.0 for di in starts.day_indices],
        dtype=np.float64,
    )
    loc_hrs = local_hours_frankfurt(starts.init_t_ns, dst_flags)
    tod_lbl = tod_bucket_labels(loc_hrs)

    ask_vols = raw_steps[:, TARGET_ASK_VOL]
    bid_vols = raw_steps[:, TARGET_BID_VOL]
    ask_v1 = np.rint(ask_vols[:, 0]).astype(np.int64)
    bid_v1 = np.rint(bid_vols[:, 0]).astype(np.int64)
    ask_l5 = np.rint(ask_vols[:, :5].sum(axis=1)).astype(np.int64)
    bid_l5 = np.rint(bid_vols[:, :5].sum(axis=1)).astype(np.int64)
    spread_before = np.rint(raw_steps[:, TARGET_SPREAD]).astype(np.int32)

    rv_300 = starts.init_raw_ctx[:, 0].astype(np.float64)
    vx_level = starts.init_raw_ctx[:, 5].astype(np.float64)

    # Representative start for CRN path-pair visualization: median total L1-5 depth.
    tot_depth = ask_l5 + bid_l5
    med_depth = float(np.median(tot_depth))
    rep_idx = int(np.argmin(np.abs(tot_depth - med_depth)))

    return {
        "start_idx": np.arange(m, dtype=np.int64),
        "day": day_strs,
        "day_code": starts.day_indices.astype(np.int64),
        "start_t": starts.start_t.astype(np.int64),
        "t_ns": starts.init_t_ns.astype(np.int64),
        "local_hour": loc_hrs.astype(np.float32),
        "tod_bucket": tod_lbl,
        "init_mid": starts.init_mid.astype(np.float64),
        "spread_before": spread_before,
        "ask_vol_1": ask_v1,
        "bid_vol_1": bid_v1,
        "ask_depth_l5": ask_l5,
        "bid_depth_l5": bid_l5,
        "rv_300": rv_300,
        "vx_level": vx_level,
        "rep_idx": rep_idx,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _finalize_summary_aggregates(
    df: pd.DataFrame,
    sizes: tuple[int, ...] | list[int],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute cross-side, depth-tercile, aggressiveness, regime, ToD, and concavity summaries."""
    if len(df) == 0:
        return {}

    # Period-wide terciles on opposite-side L1-5 depth, RV_300, and VSTOXX level.
    d_q33, d_q67 = np.percentile(df["opp_depth_l5"].to_numpy(dtype=np.float64), [100.0 / 3.0, 200.0 / 3.0])
    depth_terc = np.where(
        df["opp_depth_l5"] <= d_q33,
        "shallow",
        np.where(df["opp_depth_l5"] <= d_q67, "medium", "deep"),
    )
    rv_q33, rv_q67 = np.percentile(df["rv_300"].to_numpy(dtype=np.float64), [100.0 / 3.0, 200.0 / 3.0])
    rv_terc = np.where(df["rv_300"] <= rv_q33, "low_vol", np.where(df["rv_300"] <= rv_q67, "mid_vol", "high_vol"))
    vx_q33, vx_q67 = np.percentile(df["vx_level"].to_numpy(dtype=np.float64), [100.0 / 3.0, 200.0 / 3.0])
    vx_terc = np.where(
        df["vx_level"] <= vx_q33, "low_vstoxx", np.where(df["vx_level"] <= vx_q67, "mid_vstoxx", "high_vstoxx")
    )

    work = df.assign(depth_tercile=depth_terc, rv_regime=rv_terc, vstoxx_regime=vx_terc)

    # Combined (buy + sell averaged per start first so start-bootstrap treats each start as one unit).
    by_q: dict[str, Any] = {}
    by_side_q: dict[str, dict[str, Any]] = {"buy": {}, "sell": {}}
    for qi, q_val in enumerate(sizes):
        sub_q = work[work["q"] == q_val]
        if len(sub_q) == 0:
            continue
        per_start = sub_q.groupby("start_idx", sort=True)[list(IMPACT_COLS) + ["exec_cost_ticks"]].mean().reset_index()
        entry = _summarize_impact_subset(per_start, n_boot=n_boot, seed=seed + 10 + qi)
        entry["q"] = int(q_val)
        entry["extrapolation"] = bool(q_val >= EXTRAPOLATION_MIN_Q)
        entry["exec_cost_mean_ticks"] = float(per_start["exec_cost_ticks"].mean())
        entry["exec_cost_per_lot"] = float(per_start["exec_cost_ticks"].mean() / max(q_val, 1))
        entry["capped_share"] = float(sub_q["capped"].mean())
        entry["mean_levels_cleared"] = float(sub_q["levels_cleared"].mean())
        by_q[str(q_val)] = entry

        for side_name, side_val in (("buy", 1), ("sell", -1)):
            s_sub = sub_q[sub_q["side"] == side_val]
            s_entry = _summarize_impact_subset(s_sub, n_boot=n_boot, seed=seed + 100 + qi * 2 + (0 if side_val == 1 else 1))
            s_entry["q"] = int(q_val)
            s_entry["exec_cost_mean_ticks"] = float(s_sub["exec_cost_ticks"].mean()) if len(s_sub) else None
            by_side_q[side_name][str(q_val)] = s_entry

    by_depth_tercile = {
        terc: _summarize_impact_subset(work[work["depth_tercile"] == terc], n_boot=n_boot, seed=seed + 200 + ti)
        for ti, terc in enumerate(("shallow", "medium", "deep"))
    }
    by_depth_q: dict[str, dict[str, Any]] = {terc: {} for terc in ("shallow", "medium", "deep")}
    for qi, q_val in enumerate(sizes):
        sub_q = work[work["q"] == q_val]
        for ti, terc in enumerate(("shallow", "medium", "deep")):
            by_depth_q[terc][str(q_val)] = _summarize_impact_subset(
                sub_q[sub_q["depth_tercile"] == terc], n_boot=n_boot, seed=seed + 220 + qi * 3 + ti
            )

    by_aggressiveness = {
        grp: _summarize_impact_subset(work[work["aggr_group"] == grp], n_boot=n_boot, seed=seed + 300 + ai)
        for ai, grp in enumerate(("aggressive", "passive", "intermediate"))
    }
    by_aggr_q: dict[str, dict[str, Any]] = {"aggressive": {}, "passive": {}}
    for qi, q_val in enumerate(sizes):
        sub_q = work[work["q"] == q_val]
        for ai, grp in enumerate(("aggressive", "passive")):
            by_aggr_q[grp][str(q_val)] = _summarize_impact_subset(
                sub_q[sub_q["aggr_group"] == grp], n_boot=n_boot, seed=seed + 320 + qi * 2 + ai
            )

    by_rv_regime = {
        reg: _summarize_impact_subset(work[work["rv_regime"] == reg], n_boot=n_boot, seed=seed + 400 + ri)
        for ri, reg in enumerate(("low_vol", "mid_vol", "high_vol"))
    }
    by_vstoxx_regime = {
        reg: _summarize_impact_subset(work[work["vstoxx_regime"] == reg], n_boot=n_boot, seed=seed + 420 + ri)
        for ri, reg in enumerate(("low_vstoxx", "mid_vstoxx", "high_vstoxx"))
    }
    by_tod = {
        name: _summarize_impact_subset(work[work["tod_bucket"] == name], n_boot=n_boot, seed=seed + 450 + ti)
        for ti, (name, _, _) in enumerate(TOD_BUCKETS_LOCAL)
    }

    concavity_all = compute_simulated_concavity(work, sizes, max_q=None, n_boot=n_boot, seed=seed + 500)
    concavity_core = compute_simulated_concavity(work, sizes, max_q=EXTRAPOLATION_MIN_Q - 1, n_boot=n_boot, seed=seed + 600)

    return {
        "depth_tercile_edges_l5": [float(d_q33), float(d_q67)],
        "rv_tercile_edges": [float(rv_q33), float(rv_q67)],
        "vstoxx_tercile_edges": [float(vx_q33), float(vx_q67)],
        "by_q": by_q,
        "by_side_q": by_side_q,
        "by_depth_tercile": by_depth_tercile,
        "by_depth_q": by_depth_q,
        "by_aggressiveness": by_aggressiveness,
        "by_aggr_q": by_aggr_q,
        "by_rv_regime": by_rv_regime,
        "by_vstoxx_regime": by_vstoxx_regime,
        "by_tod": by_tod,
        "concavity_all": concavity_all,
        "concavity_core": concavity_core,
    }


def run_simulated_impact(
    run_dir: Path,
    *,
    period: str,
    out_dir: Path,
    split: str = "A",
    sizes: tuple[int, ...] = SIM_ORDER_SIZES,
    n_starts: int = 2000,
    n_paths: int = 64,
    start_seed: int = 0,
    rollout_seed: int = 1000,
    batch_size: int = 4096,
    book_only: bool = False,
    device: str = "auto",
    n_boot: int = 500,
    resume: bool = True,
    train_ref: TrainBookReference | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Run CRN twin rollouts for one checkpoint, period, and injection variant (`full` or `book_only`).

    Saves incremental parquet and JSON files atomically after each (side, q) order so interrupted
    jobs resume cleanly from the last completed order.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_name = run_dir.name
    variant = "book_only" if book_only else "full"
    file_stem = f"simulated_{run_name}_{period}" + ("_bookonly" if book_only else "")
    pq_path = out_dir / f"{file_stem}.parquet"
    js_path = out_dir / f"{file_stem}.json"

    order_list = [(side, int(q)) for q in sizes for side in (1, -1)]
    order_keys = [f"{'buy' if s == 1 else 'sell'}_{q}" for s, q in order_list]

    run_signature = {
        "run_name": run_name,
        "period": period,
        "split": split,
        "res": "2s",
        "variant": variant,
        "book_only": bool(book_only),
        "n_starts": int(n_starts),
        "n_paths": int(n_paths),
        "start_seed": int(start_seed),
        "rollout_seed": int(rollout_seed),
        "batch_size": int(batch_size),
    }

    existing_df = pd.DataFrame()
    existing_json: dict[str, Any] = {}
    completed_set: set[str] = set()

    if resume and pq_path.is_file() and js_path.is_file():
        loaded_json = json.loads(js_path.read_text())
        if all(loaded_json.get("config", {}).get(k) == v for k, v in run_signature.items()):
            existing_json = loaded_json
            existing_df = pd.read_parquet(pq_path)
            completed_set = set(loaded_json.get("completed_orders", []))
            if all(k in completed_set for k in order_keys):
                print(f"[sim] {file_stem}: already complete ({len(completed_set)} orders), skipping.", flush=True)
                return pq_path, js_path, existing_json
            print(
                f"[sim] {file_stem}: resuming with {len(completed_set)}/{len(order_keys)} orders already done.",
                flush=True,
            )

    t_all = time.perf_counter()
    ema, tf, meta, dev = load_ema_checkpoint(run_dir, device=device)
    if meta["res"] != "2s":
        raise ValueError(f"market-impact rollouts expect a 2s checkpoint, got res={meta['res']!r}")
    step_fn = make_gan_step_sampler(ema, tf, dev, batch_size=batch_size)

    universe = cfg.available_days()
    sp = cfg.split_days(split, universe)
    period_days = sp[period]

    if train_ref is None:
        ref_path = out_dir / f"train_book_ref_{split}_2s.json"
        if ref_path.is_file():
            train_ref = TrainBookReference.load(ref_path)
        else:
            train_ref = TrainBookReference.fit_split(split, "2s", universe=universe)
            train_ref.save(ref_path)

    day_arrays = [load_day_arrays(d, "2s", tf) for d in period_days]
    starts = sample_rollout_starts(
        day_arrays,
        n_starts=n_starts,
        horizon_steps=HORIZON_STEPS_MAX,
        res="2s",
        seed=start_seed,
    )
    raw_steps = extract_start_raw_steps(starts, day_arrays)
    smeta = _build_start_metadata(starts, day_arrays, raw_steps)
    rep_idx = int(smeta["rep_idx"])
    k_rep = min(REP_SAMPLE_PATHS, n_paths)

    print(
        f"[sim] {file_stem}: device={dev} | M={len(starts.init_mid)} starts | K={n_paths} paths | "
        f"H={HORIZON_STEPS_MAX} steps | running baseline...",
        flush=True,
    )
    t_base = time.perf_counter()
    base = run_rollouts(
        starts,
        step_fn,
        tf,
        res="2s",
        horizon_steps=HORIZON_STEPS_MAX,
        n_paths=n_paths,
        seed=rollout_seed,
        batch_size=batch_size,
    )
    base_mids_mean = base.mids.mean(axis=1)  # (M, 30)
    base_spread_mean = base.paths[:, :, :, TARGET_SPREAD].mean(axis=1)  # (M, 30)
    base_ask_vol_mean = base.paths[:, :, :, TARGET_ASK_VOL].mean(axis=1)  # (M, 30, 10)
    base_bid_vol_mean = base.paths[:, :, :, TARGET_BID_VOL].mean(axis=1)  # (M, 30, 10)
    base_rep_mids = base.mids[rep_idx, :k_rep, :].copy()  # (k_rep, 30)
    base_proj = {
        "projection_rate": float(base.projection_stats.projection_rate),
        "invalid_book_rate": float(base.projection_stats.invalid_book_rate),
        "n_steps": int(base.projection_stats.n_steps),
    }
    del base
    print(f"[sim] {file_stem}: baseline done in {time.perf_counter() - t_base:.1f}s.", flush=True)

    # Carry forward previously stored per-order diagnostics if resuming.
    order_details: dict[str, Any] = dict(existing_json.get("orders", {}))
    crn_pairs: dict[str, Any] = dict(existing_json.get("crn_example_pairs", {}))
    crn_pairs["rep_start"] = {
        "start_idx": rep_idx,
        "day": str(smeta["day"][rep_idx]),
        "local_hour": float(smeta["local_hour"][rep_idx]),
        "init_mid": float(smeta["init_mid"][rep_idx]),
        "spread_before": int(smeta["spread_before"][rep_idx]),
        "ask_vol_1": int(smeta["ask_vol_1"][rep_idx]),
        "bid_vol_1": int(smeta["bid_vol_1"][rep_idx]),
        "ask_depth_l5": int(smeta["ask_depth_l5"][rep_idx]),
        "bid_depth_l5": int(smeta["bid_depth_l5"][rep_idx]),
        "n_paths": int(k_rep),
        "base_mids": base_rep_mids.tolist(),
    }

    frames: list[pd.DataFrame] = [existing_df] if len(existing_df) > 0 else []

    for side, q_val in order_list:
        side_name = "buy" if side == 1 else "sell"
        key = f"{side_name}_{q_val}"
        if key in completed_set:
            continue

        t_q = time.perf_counter()
        inj = inject_starts(
            starts,
            side=side,
            q=q_val,
            transform=tf,
            raw_steps=raw_steps,
            book_only=book_only,
            train_ref=train_ref,
        )
        with_q = run_rollouts(
            inj.starts,
            step_fn,
            tf,
            res="2s",
            horizon_steps=HORIZON_STEPS_MAX,
            n_paths=n_paths,
            seed=rollout_seed,
            batch_size=batch_size,
        )

        # Signed mid impact across all 30 rollout steps (M, 30) plus immediate step 0 (M, 1).
        with_mids_mean = with_q.mids.mean(axis=1)  # (M, 30)
        delta_mids_all = float(side) * (with_mids_mean - base_mids_mean)  # (M, 30)
        impact_all_steps = np.concatenate([inj.impact_0[:, None], delta_mids_all], axis=1)  # (M, 31)

        # Spread response across steps 0..30 (M, 31).
        sp0 = inj.raw_step_new[:, TARGET_SPREAD] - raw_steps[:, TARGET_SPREAD]
        sp_post = with_q.paths[:, :, :, TARGET_SPREAD].mean(axis=1) - base_spread_mean
        spread_resp_all = np.concatenate([sp0[:, None], sp_post], axis=1)  # (M, 31)

        # Book volume response (opposite side & same side) across steps 0..30 and levels 1..10 -> (31, 10).
        if side == 1:
            opp_sl, same_sl = TARGET_ASK_VOL, TARGET_BID_VOL
            base_opp_vol, base_same_vol = base_ask_vol_mean, base_bid_vol_mean
        else:
            opp_sl, same_sl = TARGET_BID_VOL, TARGET_ASK_VOL
            base_opp_vol, base_same_vol = base_bid_vol_mean, base_ask_vol_mean

        opp_v0 = (inj.raw_step_new[:, opp_sl] - raw_steps[:, opp_sl]).mean(axis=0)  # (10,)
        same_v0 = (inj.raw_step_new[:, same_sl] - raw_steps[:, same_sl]).mean(axis=0)  # (10,)
        opp_v_post = (with_q.paths[:, :, :, opp_sl].mean(axis=1) - base_opp_vol).mean(axis=0)  # (30, 10)
        same_v_post = (with_q.paths[:, :, :, same_sl].mean(axis=1) - base_same_vol).mean(axis=0)  # (30, 10)
        delta_opp_vol_31x10 = np.vstack([opp_v0[None, :], opp_v_post])  # (31, 10)
        delta_same_vol_31x10 = np.vstack([same_v0[None, :], same_v_post])  # (31, 10)

        # Save representative start's 20 CRN path pairs for buy orders (for Group J CRN plot).
        if side == 1:
            crn_pairs[key] = {
                "q": int(q_val),
                "side": int(side),
                "init_mid_injected": float(inj.starts.init_mid[rep_idx]),
                "impact_0": float(inj.impact_0[rep_idx]),
                "with_q_mids": with_q.mids[rep_idx, :k_rep, :].tolist(),
            }

        with_proj = {
            "projection_rate": float(with_q.projection_stats.projection_rate),
            "invalid_book_rate": float(with_q.projection_stats.invalid_book_rate),
            "n_steps": int(with_q.projection_stats.n_steps),
        }
        del with_q

        aggr_ratio = float(q_val) / np.maximum(inj.opp_l1_vol_before, 1).astype(np.float64)
        aggr_group = np.where(
            aggr_ratio >= 1.0,
            "aggressive",
            np.where(aggr_ratio < 0.25, "passive", "intermediate"),
        )

        row_dict: dict[str, Any] = {
            "start_idx": smeta["start_idx"],
            "day": smeta["day"],
            "day_code": smeta["day_code"],
            "start_t": smeta["start_t"],
            "t_ns": smeta["t_ns"],
            "local_hour": smeta["local_hour"],
            "tod_bucket": smeta["tod_bucket"],
            "side": np.full(len(starts.init_mid), side, dtype=np.int8),
            "q": np.full(len(starts.init_mid), q_val, dtype=np.int32),
            "q_filled": inj.q_filled.astype(np.int32),
            "capped": inj.capped,
            "levels_hit": inj.levels_hit.astype(np.int16),
            "levels_cleared": inj.levels_cleared.astype(np.int16),
            "vol_taken_l1": inj.vol_taken_l1.astype(np.int32),
            "spread_before": smeta["spread_before"],
            "opp_l1_vol": inj.opp_l1_vol_before.astype(np.int32),
            "opp_depth_l5": inj.opp_depth_l5_before.astype(np.int32),
            "aggr_ratio": aggr_ratio.astype(np.float64),
            "aggr_group": aggr_group,
            "rv_300": smeta["rv_300"],
            "vx_level": smeta["vx_level"],
            "exec_cost_ticks": inj.exec_cost_ticks,
        }
        for h_s, h_st in zip(IMPACT_HORIZONS_S, IMPACT_HORIZON_STEPS_2S):
            row_dict[f"impact_{h_s}s"] = impact_all_steps[:, h_st]

        df_q = pd.DataFrame(row_dict)
        frames.append(df_q)
        full_df = pd.concat(frames, ignore_index=True)
        frames = [full_df]

        # Per-order horizon bootstrap and full 31-step profiles.
        h_vals = np.column_stack([impact_all_steps[:, h_st] for h_st in IMPACT_HORIZON_STEPS_2S])
        h_mean, h_lo, h_hi = start_bootstrap_means(h_vals, n_boot=n_boot, seed=rollout_seed + q_val * 3 + (0 if side == 1 else 1))
        order_details[key] = {
            "side": int(side),
            "side_name": side_name,
            "q": int(q_val),
            "extrapolation": bool(q_val >= EXTRAPOLATION_MIN_Q),
            "elapsed_s": round(time.perf_counter() - t_q, 2),
            "horizons": {
                f"{h}s": {"mean": float(h_mean[j]), "ci_low": float(h_lo[j]), "ci_high": float(h_hi[j])}
                for j, h in enumerate(IMPACT_HORIZONS_S)
            },
            "impact_mean_all_steps": impact_all_steps.mean(axis=0).tolist(),
            "spread_response_mean_all_steps": spread_resp_all.mean(axis=0).tolist(),
            "spread_response_std_all_steps": spread_resp_all.std(axis=0).tolist(),
            "delta_opp_vol_31x10": delta_opp_vol_31x10.tolist(),
            "delta_same_vol_31x10": delta_same_vol_31x10.tolist(),
            "exec_cost_mean_ticks": float(inj.exec_cost_ticks.mean()),
            "oor": inj.oor_summary,
            "projection_stats": with_proj,
        }
        completed_set.add(key)

        partial_payload: dict[str, Any] = {
            "config": run_signature,
            "meta": meta,
            "period": period,
            "n_days": len(period_days),
            "days": [d.isoformat() for d in period_days],
            "sizes": [int(x) for x in sizes],
            "horizons_s": list(IMPACT_HORIZONS_S),
            "horizons_steps": list(IMPACT_HORIZON_STEPS_2S),
            "completed_orders": [k for k in order_keys if k in completed_set],
            "complete": all(k in completed_set for k in order_keys),
            "base_projection_stats": base_proj,
            "orders": order_details,
            "crn_example_pairs": crn_pairs,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        }

        # Recompute full aggregates once all orders are complete (and also write valid checkpoints after every order).
        if partial_payload["complete"]:
            partial_payload["aggregates"] = _finalize_summary_aggregates(
                full_df, sizes, n_boot=n_boot, seed=rollout_seed + 9000
            )

        _atomic_write_parquet(pq_path, full_df)
        _atomic_write_json(js_path, partial_payload)

        i0 = float(h_mean[0])
        i60 = float(h_mean[-1])
        cap_pct = 100.0 * float(inj.capped.mean())
        print(
            f"[sim] {file_stem} | {side_name:<4} q={q_val:<3} | I_0={i0:+.4f} I_60={i60:+.4f} "
            f"| cap={cap_pct:.1f}% | {time.perf_counter() - t_q:.1f}s ({len(completed_set)}/{len(order_keys)})",
            flush=True,
        )

    final_payload = json.loads(js_path.read_text())
    return pq_path, js_path, final_payload


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run counterfactual CRN market-impact rollouts for LOB GAN.")
    ap.add_argument("--runs-dir", type=Path, default=cfg.OUT_DIR / "lobgan" / "runs")
    ap.add_argument("--run-dirs", type=Path, nargs="*", default=None, help="Explicit run directories (overrides auto-discovery).")
    ap.add_argument("--split", default="A")
    ap.add_argument("--periods", nargs="+", default=["test", "stress"], choices=("test", "stress"))
    ap.add_argument("--variants", nargs="+", default=["full", "book_only"], choices=("full", "book_only"))
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIM_ORDER_SIZES))
    ap.add_argument("--n-starts", type=int, default=2000)
    ap.add_argument("--n-paths", type=int, default=64)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--rollout-seed", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-resume", action="store_true", help="Re-run even if partial/complete outputs exist.")
    ap.add_argument("--out-dir", type=Path, default=cfg.OUT_DIR / "impact")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.run_dirs:
        run_dirs = [Path(p) for p in args.run_dirs]
    else:
        discovered = discover_main_runs(args.runs_dir, ("2s",))
        run_dirs = discovered.get("2s", [])
    if not run_dirs:
        raise SystemExit(f"no 2s main-model checkpoints found under {args.runs_dir}")

    print(f"[sim] runs ({len(run_dirs)}): {[p.name for p in run_dirs]}", flush=True)
    universe = cfg.available_days()
    ref_path = args.out_dir / f"train_book_ref_{args.split}_2s.json"
    if ref_path.is_file():
        train_ref = TrainBookReference.load(ref_path)
    else:
        train_ref = TrainBookReference.fit_split(args.split, "2s", universe=universe)
        train_ref.save(ref_path)
        print(
            f"[sim] fitted train book reference ({train_ref.n_train_steps:,} steps, "
            f"L10 median ask={train_ref.ask_vol_10_median:.1f}, bid={train_ref.bid_vol_10_median:.1f}) -> {ref_path}",
            flush=True,
        )

    sizes = tuple(int(q) for q in args.sizes)
    for rd in run_dirs:
        for period in args.periods:
            for variant in args.variants:
                run_simulated_impact(
                    rd,
                    period=period,
                    out_dir=args.out_dir,
                    split=args.split,
                    sizes=sizes,
                    n_starts=args.n_starts,
                    n_paths=args.n_paths,
                    start_seed=args.start_seed,
                    rollout_seed=args.rollout_seed,
                    batch_size=args.batch_size,
                    book_only=(variant == "book_only"),
                    device=args.device,
                    n_boot=args.n_boot,
                    resume=not args.no_resume,
                    train_ref=train_ref,
                )


if __name__ == "__main__":
    main()
