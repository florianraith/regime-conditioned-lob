"""Market-impact evaluation tests (Tests 1-9), Markdown/JSON reports, and Group J figures.

Consumes the cached empirical (`impact/empirical_{period}.json`) and simulated
(`impact/simulated_{run}_{period}[_bookonly].{json,parquet}`) artifacts without re-running the
model, evaluates all nine validation tests across June test and April stress over multiple seeds,
rechecks 64 s model drift from `reports/json/*_eval_best.json`, logs out-of-range injection
percentiles and extrapolation buckets (`q >= 100` or `< 200` real events), and writes:
  - `reports/impact_report.json` and `reports/impact_report.md`
  - 20 diagnostic figures (PNG 300 dpi + PDF) in `figures/j_task3/` registered in `figures/INDEX.md`

CLI:
  uv run python -m lobgen.lobgan.impact_report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.lobgan.inject import (
    EMPIRICAL_SIZE_BUCKETS,
    EXTRAPOLATION_MIN_Q,
    IMPACT_HORIZONS_S,
    MIN_VALIDATED_REAL_EVENTS,
    SIM_ORDER_SIZES,
    TOD_BUCKETS_LOCAL,
)
from lobgen.lobgan.report_extras import (
    GAN_COLOR,
    KNN_COLOR,
    RANGE_COLOR,
    REAL_COLOR,
    SEED_COLORS,
    _save_fig,
    _style_axis,
    update_figures_index,
)

PERIOD_LABELS: dict[str, str] = {"test": "June test", "stress": "April stress"}
APRIL_COLOR = "#d62728"
BOOKONLY_COLOR = "#2ca02c"
PASSIVE_COLOR = "#7f7f7f"
AGGR_COLOR = "#d62728"
DEPTH_COLORS: dict[str, str] = {"shallow": "#d62728", "medium": "#ff7f0e", "deep": "#1f77b4"}
TOD_COLORS: tuple[str, ...] = ("#d62728", "#1f77b4", "#2ca02c")


def _fmt(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _interp_sim_at_q(sim_by_q: dict[str, Any], target_q: float, horizon_key: str) -> float | None:
    """Evaluate simulated impact at arbitrary `target_q` via log-q linear interpolation."""
    pairs: list[tuple[float, float]] = []
    for q_str, entry in sim_by_q.items():
        m = entry.get("horizons", {}).get(horizon_key, {}).get("mean")
        if m is not None and math.isfinite(m):
            pairs.append((float(q_str), float(m)))
    if not pairs:
        return None
    pairs.sort(key=lambda x: x[0])
    qs = np.array([p[0] for p in pairs], dtype=np.float64)
    ys = np.array([p[1] for p in pairs], dtype=np.float64)
    if target_q <= qs[0]:
        return float(ys[0])
    if target_q >= qs[-1]:
        return float(ys[-1])
    return float(np.interp(np.log(target_q), np.log(qs), ys))


def discover_impact_artifacts(
    impact_dir: Path,
    *,
    periods: tuple[str, ...] = ("test", "stress"),
) -> dict[str, Any]:
    """Locate empirical and simulated JSON/parquet files under `impact_dir`."""
    impact_dir = Path(impact_dir)
    empirical: dict[str, dict[str, Any]] = {}
    sim_full: dict[str, list[dict[str, Any]]] = {p: [] for p in periods}
    sim_bookonly: dict[str, list[dict[str, Any]]] = {p: [] for p in periods}

    for p in periods:
        ep = impact_dir / f"empirical_{p}.json"
        if ep.is_file():
            empirical[p] = json.loads(ep.read_text())

        for jp in sorted(impact_dir.glob(f"simulated_*_{p}.json")):
            data = json.loads(jp.read_text())
            if data.get("config", {}).get("book_only", False):
                continue
            data["_json_path"] = str(jp)
            pq = jp.with_suffix(".parquet")
            if pq.is_file():
                data["_parquet_path"] = str(pq)
            sim_full[p].append(data)

        for jp in sorted(impact_dir.glob(f"simulated_*_{p}_bookonly.json")):
            data = json.loads(jp.read_text())
            data["_json_path"] = str(jp)
            pq = jp.with_suffix(".parquet")
            if pq.is_file():
                data["_parquet_path"] = str(pq)
            sim_bookonly[p].append(data)

    # Sort each period's runs deterministically by seed then run name.
    for p in periods:
        sim_full[p].sort(key=lambda d: (int(d.get("meta", {}).get("seed", 0)), str(d.get("config", {}).get("run_name", ""))))
        sim_bookonly[p].sort(
            key=lambda d: (int(d.get("meta", {}).get("seed", 0)), str(d.get("config", {}).get("run_name", "")))
        )

    return {"empirical": empirical, "sim_full": sim_full, "sim_bookonly": sim_bookonly}


def _mean_across_runs(runs: list[dict[str, Any]], getter) -> tuple[float | None, float | None]:
    vals = [v for r in runs if (v := getter(r)) is not None and math.isfinite(v)]
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def _seed_pooled_by_q(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Average `aggregates.by_q` curves across seeds, keeping cross-seed std and CI bounds."""
    if not runs:
        return {}
    all_qs = sorted({int(q) for r in runs for q in r.get("aggregates", {}).get("by_q", {}).keys()})
    out: dict[str, Any] = {}
    for q in all_qs:
        qs = str(q)
        horizons: dict[str, Any] = {}
        for h in IMPACT_HORIZONS_S:
            hk = f"{h}s"
            means = [
                r["aggregates"]["by_q"][qs]["horizons"][hk]["mean"]
                for r in runs
                if qs in r.get("aggregates", {}).get("by_q", {})
                and r["aggregates"]["by_q"][qs]["horizons"][hk]["mean"] is not None
            ]
            los = [
                r["aggregates"]["by_q"][qs]["horizons"][hk]["ci_low"]
                for r in runs
                if qs in r.get("aggregates", {}).get("by_q", {})
                and r["aggregates"]["by_q"][qs]["horizons"][hk]["ci_low"] is not None
            ]
            his = [
                r["aggregates"]["by_q"][qs]["horizons"][hk]["ci_high"]
                for r in runs
                if qs in r.get("aggregates", {}).get("by_q", {})
                and r["aggregates"]["by_q"][qs]["horizons"][hk]["ci_high"] is not None
            ]
            horizons[hk] = {
                "mean": float(np.mean(means)) if means else None,
                "seed_std": float(np.std(means, ddof=0)) if means else None,
                "seed_min": float(np.min(means)) if means else None,
                "seed_max": float(np.max(means)) if means else None,
                "ci_low": float(np.mean(los)) if los else None,
                "ci_high": float(np.mean(his)) if his else None,
            }
        i0 = horizons["0s"]["mean"]
        i60 = horizons["60s"]["mean"]
        exec_costs = [
            r["aggregates"]["by_q"][qs].get("exec_cost_mean_ticks")
            for r in runs
            if qs in r.get("aggregates", {}).get("by_q", {})
        ]
        exec_costs = [c for c in exec_costs if c is not None]
        out[qs] = {
            "q": q,
            "extrapolation": bool(q >= EXTRAPOLATION_MIN_Q),
            "horizons": horizons,
            "decay_60_over_0": float(i60 / i0) if (i0 is not None and i60 is not None and abs(i0) > 1e-9) else None,
            "exec_cost_mean_ticks": float(np.mean(exec_costs)) if exec_costs else None,
        }
    return out


def load_64s_drift_recheck(
    run_names: list[str],
    eval_json_dir: Path,
) -> dict[str, Any]:
    """Read 64 s rollout drift & validity metrics from `reports/json/{run}_eval_best.json`."""
    eval_json_dir = Path(eval_json_dir)
    out: dict[str, Any] = {}
    for rn in sorted(set(run_names)):
        p = eval_json_dir / f"{rn}_eval_best.json"
        if not p.is_file():
            out[rn] = {"found": False}
            continue
        raw = json.loads(p.read_text())
        rec: dict[str, Any] = {"found": True, "eval_json": str(p), "seed": raw.get("meta", {}).get("seed")}
        for period in ("test", "stress"):
            sub = raw.get(period, {})
            lh64 = sub.get("long_horizon", {}).get("64s", {})
            hret = lh64.get("horizon_return", {})
            drift = lh64.get("drift", {})
            bc = lh64.get("blowup_collapse", {})
            bv = lh64.get("book_validity", {})
            real_std = hret.get("real_std")
            gen_std = hret.get("gen_std")
            rec[period] = {
                "ret_real_mean": hret.get("real_mean"),
                "ret_gen_mean": hret.get("gen_mean"),
                "ret_real_std": real_std,
                "ret_gen_std": gen_std,
                "ret_std_ratio": (float(gen_std) / float(real_std)) if (real_std and gen_std is not None) else None,
                "depth_drift_ratio": drift.get("depth_ratio_gen_end_over_start"),
                "spread_drift_ratio": drift.get("spread_ratio_gen_end_over_start"),
                "blowup_rate": bc.get("blowup_rate"),
                "collapse_rate": bc.get("collapse_rate"),
                "projection_rate": bv.get("projection_rate"),
                "invalid_book_rate": bv.get("invalid_book_rate"),
            }
        out[rn] = rec
    return out


def _evaluate_period_tests(
    period: str,
    emp: dict[str, Any] | None,
    full_runs: list[dict[str, Any]],
    bo_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Tests 1-6, 8, 9 and OOR summary for one period (June test or April stress)."""
    pooled_q = _seed_pooled_by_q(full_runs)
    tests: dict[str, Any] = {}

    # --- Test 1: Concavity (delta < 1 with 95% CI upper bound < 1 per horizon) ---
    t1_horizons: dict[str, Any] = {}
    t1_all_pass = True
    t1_any = False
    for h in IMPACT_HORIZONS_S:
        hk = f"{h}s"
        deltas, los, his = [], [], []
        for r in full_runs:
            c = r.get("aggregates", {}).get("concavity_all", {}).get("by_horizon", {}).get(hk, {})
            if c.get("delta") is not None:
                deltas.append(float(c["delta"]))
                los.append(float(c["ci_low"]))
                his.append(float(c["ci_high"]))
        core_deltas = [
            float(r["aggregates"]["concavity_core"]["by_horizon"][hk]["delta"])
            for r in full_runs
            if r.get("aggregates", {}).get("concavity_core", {}).get("by_horizon", {}).get(hk, {}).get("delta") is not None
        ]
        real_c = (emp or {}).get("concavity_validated", {}).get("by_horizon", {}).get(hk, {})
        if deltas:
            t1_any = True
            d_mean = float(np.mean(deltas))
            ci_lo = float(np.mean(los))
            ci_hi = float(np.mean(his))
            # Strict check: every seed's 95% CI upper bound is below 1.0.
            h_pass = all(hi < 1.0 for hi in his) and all(d < 1.0 for d in deltas)
            t1_all_pass = t1_all_pass and h_pass
        else:
            d_mean = ci_lo = ci_hi = None
            h_pass = False
            t1_all_pass = False
        t1_horizons[hk] = {
            "sim_delta": d_mean,
            "sim_ci_low": ci_lo,
            "sim_ci_high": ci_hi,
            "sim_delta_core_lt100": float(np.mean(core_deltas)) if core_deltas else None,
            "real_delta": real_c.get("delta"),
            "real_ci_low": real_c.get("ci_low"),
            "real_ci_high": real_c.get("ci_high"),
            "pass": bool(h_pass),
        }
    tests["test_1_concavity"] = {
        "pass": bool(t1_any and t1_all_pass),
        "by_horizon": t1_horizons,
    }

    # --- Test 2: Aggressive vs passive (q >= L1 vs q < 0.25 L1) ---
    t2_horizons: dict[str, Any] = {}
    t2_all_pass = True
    t2_any = False
    for h in IMPACT_HORIZONS_S:
        hk = f"{h}s"
        ag_m, _ = _mean_across_runs(
            full_runs, lambda r: r.get("aggregates", {}).get("by_aggressiveness", {}).get("aggressive", {}).get("horizons", {}).get(hk, {}).get("mean")
        )
        pa_m, _ = _mean_across_runs(
            full_runs, lambda r: r.get("aggregates", {}).get("by_aggressiveness", {}).get("passive", {}).get("horizons", {}).get(hk, {}).get("mean")
        )
        real_ag = (emp or {}).get("by_aggressiveness", {}).get("aggressive", {}).get("horizons", {}).get(hk, {}).get("mean")
        real_pa = (emp or {}).get("by_aggressiveness", {}).get("passive", {}).get("horizons", {}).get(hk, {}).get("mean")
        if ag_m is not None and pa_m is not None:
            t2_any = True
            h_pass = ag_m > pa_m
            t2_all_pass = t2_all_pass and h_pass
        else:
            h_pass = False
            t2_all_pass = False
        t2_horizons[hk] = {
            "sim_aggressive": ag_m,
            "sim_passive": pa_m,
            "sim_diff": (ag_m - pa_m) if (ag_m is not None and pa_m is not None) else None,
            "real_aggressive": real_ag,
            "real_passive": real_pa,
            "pass": bool(h_pass),
        }
    tests["test_2_aggressive_vs_passive"] = {
        "pass": bool(t2_any and t2_all_pass),
        "by_horizon": t2_horizons,
    }

    # --- Test 3: Depth terciles (deeper book -> smaller impact) ---
    t3_horizons: dict[str, Any] = {}
    t3_all_pass = True
    t3_strict_mono = True
    t3_any = False
    for h in IMPACT_HORIZONS_S:
        hk = f"{h}s"
        sh, _ = _mean_across_runs(
            full_runs, lambda r: r.get("aggregates", {}).get("by_depth_tercile", {}).get("shallow", {}).get("horizons", {}).get(hk, {}).get("mean")
        )
        md, _ = _mean_across_runs(
            full_runs, lambda r: r.get("aggregates", {}).get("by_depth_tercile", {}).get("medium", {}).get("horizons", {}).get(hk, {}).get("mean")
        )
        dp, _ = _mean_across_runs(
            full_runs, lambda r: r.get("aggregates", {}).get("by_depth_tercile", {}).get("deep", {}).get("horizons", {}).get(hk, {}).get("mean")
        )
        r_sh = (emp or {}).get("by_depth_tercile", {}).get("shallow", {}).get("horizons", {}).get(hk, {}).get("mean")
        r_md = (emp or {}).get("by_depth_tercile", {}).get("medium", {}).get("horizons", {}).get(hk, {}).get("mean")
        r_dp = (emp or {}).get("by_depth_tercile", {}).get("deep", {}).get("horizons", {}).get(hk, {}).get("mean")
        if sh is not None and dp is not None:
            t3_any = True
            h_pass = dp < sh
            mono = (md is not None) and (sh > md > dp)
            t3_all_pass = t3_all_pass and h_pass
            t3_strict_mono = t3_strict_mono and mono
        else:
            h_pass = False
            mono = False
            t3_all_pass = False
            t3_strict_mono = False
        t3_horizons[hk] = {
            "sim_shallow": sh,
            "sim_medium": md,
            "sim_deep": dp,
            "real_shallow": r_sh,
            "real_medium": r_md,
            "real_deep": r_dp,
            "pass_deep_lt_shallow": bool(h_pass),
            "strict_monotonic": bool(mono),
        }
    tests["test_3_depth"] = {
        "pass": bool(t3_any and t3_all_pass),
        "strict_monotonic_all_horizons": bool(t3_any and t3_strict_mono),
        "by_horizon": t3_horizons,
    }

    # --- Test 4: Decay (I_60 / I_0), simulated vs real ---
    sim_decay_by_q: dict[str, Any] = {}
    core_ratios: list[float] = []
    for qs, entry in pooled_q.items():
        d_val = entry.get("decay_60_over_0")
        sim_decay_by_q[qs] = {
            "I_0": entry["horizons"]["0s"]["mean"],
            "I_60": entry["horizons"]["60s"]["mean"],
            "decay_60_over_0": d_val,
            "extrapolation": entry["extrapolation"],
        }
        if d_val is not None and int(qs) >= 5 and not entry["extrapolation"]:
            core_ratios.append(d_val)
    real_decay_by_bucket: dict[str, Any] = {}
    real_core_ratios: list[float] = []
    if emp is not None:
        for lbl, b_entry in emp.get("by_bucket", {}).items():
            d_val = b_entry.get("decay_60_over_0")
            real_decay_by_bucket[lbl] = {
                "I_0": b_entry["horizons"]["0s"]["mean"],
                "I_60": b_entry["horizons"]["60s"]["mean"],
                "decay_60_over_0": d_val,
                "n_events": b_entry["n_events"],
                "extrapolation": b_entry["extrapolation"],
            }
            if d_val is not None and b_entry.get("validated", False):
                real_core_ratios.append(d_val)
    tests["test_4_decay"] = {
        "reported": True,
        "sim_median_decay_core": float(np.median(core_ratios)) if core_ratios else None,
        "real_overall_decay": (emp or {}).get("overall", {}).get("decay_60_over_0"),
        "real_median_decay_validated": float(np.median(real_core_ratios)) if real_core_ratios else None,
        "sim_by_q": sim_decay_by_q,
        "real_by_bucket": real_decay_by_bucket,
    }

    # --- Test 5: Buy/sell symmetry ---
    sym_rows: list[dict[str, Any]] = []
    rel_diffs: list[float] = []
    for qs in sorted(pooled_q.keys(), key=int):
        for h in (0, 10, 60):
            hk = f"{h}s"
            buy_m, _ = _mean_across_runs(
                full_runs, lambda r: r.get("aggregates", {}).get("by_side_q", {}).get("buy", {}).get(qs, {}).get("horizons", {}).get(hk, {}).get("mean")
            )
            sell_m, _ = _mean_across_runs(
                full_runs, lambda r: r.get("aggregates", {}).get("by_side_q", {}).get("sell", {}).get(qs, {}).get("horizons", {}).get(hk, {}).get("mean")
            )
            if buy_m is None or sell_m is None:
                continue
            denom = 0.5 * (abs(buy_m) + abs(sell_m))
            rel = abs(buy_m - sell_m) / denom if denom > 1e-4 else 0.0
            if int(qs) >= 5:
                rel_diffs.append(rel)
            sym_rows.append(
                {"q": int(qs), "horizon": hk, "buy": buy_m, "sell": sell_m, "abs_diff": abs(buy_m - sell_m), "rel_diff": rel}
            )
    med_rel = float(np.median(rel_diffs)) if rel_diffs else None
    tests["test_5_symmetry"] = {
        "pass": bool(med_rel is not None and med_rel < 0.25),
        "median_rel_diff_q_ge_5": med_rel,
        "max_rel_diff_q_ge_5": float(np.max(rel_diffs)) if rel_diffs else None,
        "rows": sym_rows,
    }

    # --- Test 6: Simulated vs real (only validated buckets: n >= 200 and q_min < 100) ---
    t6_cells: list[dict[str, Any]] = []
    n_inside = 0
    n_validated_cells = 0
    if emp is not None and pooled_q:
        for lbl, lo, hi in EMPIRICAL_SIZE_BUCKETS:
            b_entry = emp["by_bucket"].get(lbl)
            if b_entry is None:
                continue
            n_ev = int(b_entry["n_events"])
            mean_q = b_entry.get("mean_abs_q")
            is_extrap = bool(lo >= EXTRAPOLATION_MIN_Q or n_ev < MIN_VALIDATED_REAL_EVENTS)
            if mean_q is None:
                continue
            for h in IMPACT_HORIZONS_S:
                hk = f"{h}s"
                r_h = b_entry["horizons"][hk]
                r_m, r_lo, r_hi = r_h["mean"], r_h["ci_low"], r_h["ci_high"]
                s_m = _interp_sim_at_q(pooled_q, float(mean_q), hk)
                inside = (
                    s_m is not None
                    and r_lo is not None
                    and r_hi is not None
                    and (r_lo <= s_m <= r_hi)
                )
                if not is_extrap:
                    n_validated_cells += 1
                    if inside:
                        n_inside += 1
                t6_cells.append(
                    {
                        "bucket": lbl,
                        "n_events": n_ev,
                        "mean_abs_q": float(mean_q),
                        "extrapolation": is_extrap,
                        "horizon": hk,
                        "real_mean": r_m,
                        "real_ci_low": r_lo,
                        "real_ci_high": r_hi,
                        "sim_interp": s_m,
                        "inside_95_band": bool(inside),
                    }
                )
    tests["test_6_sim_vs_real"] = {
        "n_validated_cells": n_validated_cells,
        "n_inside_band": n_inside,
        "inside_share": float(n_inside / n_validated_cells) if n_validated_cells > 0 else None,
        "pass": bool(n_validated_cells > 0 and (n_inside / n_validated_cells) >= 0.5),
        "cells": t6_cells,
    }

    # --- Test 8: Seed stability ---
    cvs: list[float] = []
    seed_rows: list[dict[str, Any]] = []
    if len(full_runs) >= 2:
        for qs, entry in pooled_q.items():
            for h in IMPACT_HORIZONS_S:
                hk = f"{h}s"
                m = entry["horizons"][hk]["mean"]
                sd = entry["horizons"][hk]["seed_std"]
                if m is not None and sd is not None and abs(m) > 1e-3:
                    cv = sd / abs(m)
                    cvs.append(cv)
                    seed_rows.append({"q": int(qs), "horizon": hk, "mean": m, "seed_std": sd, "cv": cv})
    med_cv = float(np.median(cvs)) if cvs else None
    tests["test_8_seed_stability"] = {
        "n_seeds": len(full_runs),
        "median_cv": med_cv,
        "max_cv": float(np.max(cvs)) if cvs else None,
        "pass": bool(len(full_runs) >= 2 and med_cv is not None and med_cv < 0.20),
        "rows": seed_rows,
    }

    # --- Test 9: Book-only share ---
    bo_by_name = {r.get("config", {}).get("run_name"): r for r in bo_runs}
    matched_pairs = [(r, bo_by_name[rn]) for r in full_runs if (rn := r.get("config", {}).get("run_name")) in bo_by_name]
    t9_rows: list[dict[str, Any]] = []
    post_shares: list[float] = []
    total_shares_60s: list[float] = []
    for qs in sorted(pooled_q.keys(), key=int):
        for h in (2, 6, 10, 30, 60):
            hk = f"{h}s"
            full_vals = [
                f_r["aggregates"]["by_q"][qs]["horizons"][hk]["mean"]
                for f_r, _ in matched_pairs
                if qs in f_r.get("aggregates", {}).get("by_q", {})
            ]
            bo_vals = [
                b_r["aggregates"]["by_q"][qs]["horizons"][hk]["mean"]
                for _, b_r in matched_pairs
                if qs in b_r.get("aggregates", {}).get("by_q", {})
            ]
            i0_vals = [
                f_r["aggregates"]["by_q"][qs]["horizons"]["0s"]["mean"]
                for f_r, _ in matched_pairs
                if qs in f_r.get("aggregates", {}).get("by_q", {})
            ]
            if not full_vals or not bo_vals:
                continue
            f_m = float(np.mean(full_vals))
            b_m = float(np.mean(bo_vals))
            i0_m = float(np.mean(i0_vals))
            tot_share = float(b_m / f_m) if abs(f_m) > 1e-4 else None
            # Post-injection reaction (I_h - I_0) isolates book-state vs flow-input dynamic response.
            f_dyn = f_m - i0_m
            b_dyn = b_m - i0_m
            dyn_share = float(b_dyn / f_dyn) if abs(f_dyn) > 1e-4 else None
            if h == 60 and tot_share is not None:
                total_shares_60s.append(tot_share)
            if h == 60 and dyn_share is not None:
                post_shares.append(dyn_share)
            t9_rows.append(
                {
                    "q": int(qs),
                    "horizon": hk,
                    "full_mean": f_m,
                    "book_only_mean": b_m,
                    "flow_contribution": f_m - b_m,
                    "book_only_total_share": tot_share,
                    "book_only_post_reaction_share": dyn_share,
                }
            )
    tests["test_9_book_only"] = {
        "n_matched_seeds": len(matched_pairs),
        "median_book_only_share_60s": float(np.median(total_shares_60s)) if total_shares_60s else None,
        "median_book_only_post_reaction_share_60s": float(np.median(post_shares)) if post_shares else None,
        "rows": t9_rows,
    }

    # --- OOR summary averaged across buy & sell from first run (start books are identical across seeds) ---
    oor_by_q: dict[str, Any] = {}
    if full_runs:
        ref_orders = full_runs[0].get("orders", {})
        for qs in sorted(pooled_q.keys(), key=int):
            entries = [ref_orders[k]["oor"] for k in (f"buy_{qs}", f"sell_{qs}") if k in ref_orders and ref_orders[k].get("oor")]
            if entries:
                oor_by_q[qs] = {
                    "q": int(qs),
                    "extrapolation": bool(int(qs) >= EXTRAPOLATION_MIN_Q),
                    "capped_share": float(np.mean([e["capped_share"] for e in entries])),
                    "spread_pct_mean": float(np.mean([e["spread_pct_mean"] for e in entries])),
                    "spread_pct_p95": float(np.mean([e["spread_pct_p95"] for e in entries])),
                    "spread_gt_p99_share": float(np.mean([e["spread_gt_p99_share"] for e in entries])),
                    "l1_vol_pct_mean": float(np.mean([e["l1_vol_pct_mean"] for e in entries])),
                    "l1_vol_pct_p05": float(np.mean([e["l1_vol_pct_p05"] for e in entries])),
                    "l1_vol_pct_p95": float(np.mean([e["l1_vol_pct_p95"] for e in entries])),
                    "abs_signed_vol_pct_mean": float(np.mean([e["abs_signed_vol_pct_mean"] for e in entries])),
                    "abs_signed_vol_gt_p99_share": float(np.mean([e["abs_signed_vol_gt_p99_share"] for e in entries])),
                    "abs_signed_vol_gt_max_share": float(np.mean([e["abs_signed_vol_gt_max_share"] for e in entries])),
                }

    return {
        "period": period,
        "n_seeds_full": len(full_runs),
        "n_seeds_bookonly": len(bo_runs),
        "pooled_by_q": pooled_q,
        "tests": tests,
        "oor_by_q": oor_by_q,
    }


def evaluate_impact_tests(
    artifacts: dict[str, Any],
    *,
    eval_json_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all 9 tests across June test and April stress plus 64 s drift recheck."""
    per_period: dict[str, Any] = {}
    all_run_names: list[str] = []
    for p in ("test", "stress"):
        full_runs = artifacts["sim_full"].get(p, [])
        bo_runs = artifacts["sim_bookonly"].get(p, [])
        emp = artifacts["empirical"].get(p)
        all_run_names.extend([r["config"]["run_name"] for r in full_runs if "config" in r])
        per_period[p] = _evaluate_period_tests(p, emp, full_runs, bo_runs)

    # --- Test 7: Calm (June test) vs Crisis (April stress) ---
    t7_rows: list[dict[str, Any]] = []
    sim_ratios_60: list[float] = []
    sim_ratios_all: list[float] = []
    june_q = per_period["test"]["pooled_by_q"]
    april_q = per_period["stress"]["pooled_by_q"]
    for qs in sorted(set(june_q) & set(april_q), key=int):
        for h in IMPACT_HORIZONS_S:
            hk = f"{h}s"
            jm = june_q[qs]["horizons"][hk]["mean"]
            am = april_q[qs]["horizons"][hk]["mean"]
            if jm is not None and am is not None and abs(jm) > 1e-4:
                ratio = float(am / jm)
                sim_ratios_all.append(ratio)
                if h == 60:
                    sim_ratios_60.append(ratio)
            else:
                ratio = None
            t7_rows.append({"q": int(qs), "horizon": hk, "june": jm, "april": am, "ratio_april_over_june": ratio})

    real_ratios: list[float] = []
    emp_j = artifacts["empirical"].get("test")
    emp_a = artifacts["empirical"].get("stress")
    if emp_j and emp_a:
        for lbl, lo, _ in EMPIRICAL_SIZE_BUCKETS:
            if lo >= EXTRAPOLATION_MIN_Q:
                continue
            bj = emp_j["by_bucket"].get(lbl, {})
            ba = emp_a["by_bucket"].get(lbl, {})
            if bj.get("n_events", 0) >= MIN_VALIDATED_REAL_EVENTS and ba.get("n_events", 0) >= MIN_VALIDATED_REAL_EVENTS:
                jm = bj["horizons"]["60s"]["mean"]
                am = ba["horizons"]["60s"]["mean"]
                if jm and am and abs(jm) > 1e-4:
                    real_ratios.append(float(am / jm))

    med_sim_ratio = float(np.median(sim_ratios_all)) if sim_ratios_all else None
    test_7 = {
        "pass": bool(med_sim_ratio is not None and med_sim_ratio > 1.0),
        "sim_median_ratio_all": med_sim_ratio,
        "sim_median_ratio_60s": float(np.median(sim_ratios_60)) if sim_ratios_60 else None,
        "real_median_ratio_60s_validated": float(np.median(real_ratios)) if real_ratios else None,
        "rows": t7_rows,
    }

    drift_recheck = (
        load_64s_drift_recheck(all_run_names, eval_json_dir)
        if eval_json_dir is not None and eval_json_dir.is_dir()
        else {}
    )

    return {
        "periods": per_period,
        "test_7_calm_vs_crisis": test_7,
        "drift_64s_recheck": drift_recheck,
    }


# ---------------------------------------------------------------------------
# Plotting suite: 20 market-impact diagnostic and Group J figures
# ---------------------------------------------------------------------------


def _plot_1_impact_curves_by_size(artifacts: dict[str, Any], eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=False)
    sel_qs = (2, 10, 50, 100, 500)
    sel_buckets = (("2-4", 2), ("10-24", 10), ("50-99", 50), ("100-249", 100))
    colors = plt.cm.viridis(np.linspace(0.12, 0.90, len(sel_qs)))

    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        pooled = eval_res["periods"][period]["pooled_by_q"]
        emp = artifacts["empirical"].get(period)
        hs = np.asarray(IMPACT_HORIZONS_S, dtype=np.float64)

        for ci, q in enumerate(sel_qs):
            entry = pooled.get(str(q))
            if not entry:
                continue
            ys = [entry["horizons"][f"{h}s"]["mean"] for h in IMPACT_HORIZONS_S]
            lo = [entry["horizons"][f"{h}s"]["ci_low"] for h in IMPACT_HORIZONS_S]
            hi = [entry["horizons"][f"{h}s"]["ci_high"] for h in IMPACT_HORIZONS_S]
            ls = "--" if q >= EXTRAPOLATION_MIN_Q else "-"
            tag = " [extrap]" if q >= EXTRAPOLATION_MIN_Q else ""
            ax.plot(hs, ys, color=colors[ci], linestyle=ls, marker="o", ms=4, lw=1.8, label=f"Sim q={q}{tag}")
            if all(v is not None for v in lo) and all(v is not None for v in hi):
                ax.fill_between(hs, lo, hi, color=colors[ci], alpha=0.12)

        if emp is not None:
            for lbl, match_q in sel_buckets:
                b = emp["by_bucket"].get(lbl)
                if not b or b["n_events"] < 20:
                    continue
                ci = sel_qs.index(match_q)
                ys = [b["horizons"][f"{h}s"]["mean"] for h in IMPACT_HORIZONS_S]
                ax.plot(hs, ys, color=colors[ci], linestyle=":", marker="x", ms=5, lw=1.4, label=f"Real {lbl} (n={b['n_events']:,})")

        ax.set_title(f"{PERIOD_LABELS[period]}: Impact vs Horizon (0–60 s)")
        ax.set_xlabel("Horizon h (seconds)")
        ax.set_ylabel("Signed mid-price impact (ticks)")
        ax.legend(fontsize=7.2, ncol=2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j01_impact_curves_by_size")
    return ("j_task3/j01_impact_curves_by_size.png", "Group J: Impact curves over 0-60 s by order size, simulated vs real (June and April)")


def _plot_2_impact_vs_size_loglog(artifacts: dict[str, Any], eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        pooled = eval_res["periods"][period]["pooled_by_q"]
        emp = artifacts["empirical"].get(period)

        for hk, col, mk in (("0s", "#7f7f7f", "s"), ("10s", KNN_COLOR, "^"), ("60s", GAN_COLOR, "o")):
            qs, ys = [], []
            for q_str in sorted(pooled.keys(), key=int):
                m = pooled[q_str]["horizons"][hk]["mean"]
                if m is not None and m > 0:
                    qs.append(float(q_str))
                    ys.append(float(m))
            if qs:
                ax.loglog(qs, ys, color=col, marker=mk, lw=1.8, ms=5, label=f"Sim h={hk}")

        if emp is not None:
            r_qs, r_ys, r_val = [], [], []
            for lbl, lo, _ in EMPIRICAL_SIZE_BUCKETS:
                b = emp["by_bucket"].get(lbl)
                if not b or b["mean_abs_q"] is None:
                    continue
                m60 = b["horizons"]["60s"]["mean"]
                if m60 is not None and m60 > 0:
                    r_qs.append(float(b["mean_abs_q"]))
                    r_ys.append(float(m60))
                    r_val.append(bool(b.get("validated", False)))
            if r_qs:
                r_qs_a, r_ys_a, r_val_a = np.array(r_qs), np.array(r_ys), np.array(r_val)
                if np.any(r_val_a):
                    ax.loglog(r_qs_a[r_val_a], r_ys_a[r_val_a], "o--", color=REAL_COLOR, ms=5.5, lw=1.6, label="Real 60s (n>=200)")
                if np.any(~r_val_a):
                    ax.loglog(r_qs_a[~r_val_a], r_ys_a[~r_val_a], "x", color=REAL_COLOR, ms=6, label="Real 60s (extrap)")

        # Square-root reference line anchored at sim q=10, h=60s (or first positive point).
        anchor_q = 10.0
        anchor_y = _interp_sim_at_q(pooled, anchor_q, "60s")
        if anchor_y is not None and anchor_y > 0:
            grid_q = np.geomspace(1.0, 500.0, 50)
            ax.loglog(grid_q, anchor_y * (grid_q / anchor_q) ** 0.5, "k:", lw=1.3, alpha=0.8, label=r"$\propto \sqrt{q}$ ($\delta=0.5$)")

        ax.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.22, label="Extrapolation (q>=100)")
        ax.set_title(f"{PERIOD_LABELS[period]}: Log-Log Impact vs Size")
        ax.set_xlabel("Order size q (lots)")
        ax.set_ylabel("Signed impact (ticks)")
        ax.legend(fontsize=7.8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j02_impact_vs_size_loglog")
    return ("j_task3/j02_impact_vs_size_loglog.png", "Group J: Log-log impact against size q with square-root reference and extrapolation region")


def _plot_3_impact_exponent_by_horizon(eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    hs = np.asarray(IMPACT_HORIZONS_S, dtype=np.float64)
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        t1 = eval_res["periods"][period]["tests"]["test_1_concavity"]["by_horizon"]
        s_d = [t1[f"{h}s"]["sim_delta"] for h in IMPACT_HORIZONS_S]
        s_lo = [t1[f"{h}s"]["sim_ci_low"] for h in IMPACT_HORIZONS_S]
        s_hi = [t1[f"{h}s"]["sim_ci_high"] for h in IMPACT_HORIZONS_S]
        r_d = [t1[f"{h}s"]["real_delta"] for h in IMPACT_HORIZONS_S]
        r_lo = [t1[f"{h}s"]["real_ci_low"] for h in IMPACT_HORIZONS_S]
        r_hi = [t1[f"{h}s"]["real_ci_high"] for h in IMPACT_HORIZONS_S]

        ok_s = [i for i, v in enumerate(s_d) if v is not None]
        if ok_s:
            y = np.array([s_d[i] for i in ok_s])
            yerr = np.vstack([y - np.array([s_lo[i] for i in ok_s]), np.array([s_hi[i] for i in ok_s]) - y])
            ax.errorbar(hs[ok_s] - 0.5, y, yerr=np.maximum(yerr, 0.0), fmt="o-", color=GAN_COLOR, capsize=3, lw=1.8, label="Simulated (95% CI)")

        ok_r = [i for i, v in enumerate(r_d) if v is not None]
        if ok_r:
            y = np.array([r_d[i] for i in ok_r])
            yerr = np.vstack([y - np.array([r_lo[i] for i in ok_r]), np.array([r_hi[i] for i in ok_r]) - y])
            ax.errorbar(hs[ok_r] + 0.5, y, yerr=np.maximum(yerr, 0.0), fmt="s--", color=REAL_COLOR, capsize=3, lw=1.6, label="Real (95% day-boot CI)")

        ax.axhline(0.5, color="#555555", linestyle="--", lw=1.2, label=r"Square-root ($\delta=0.5$)")
        ax.axhline(1.0, color=APRIL_COLOR, linestyle=":", lw=1.2, label=r"Linear ($\delta=1.0$)")
        ax.set_title(f"{PERIOD_LABELS[period]}: Concavity Exponent $\\delta$ vs Horizon")
        ax.set_xlabel("Horizon h (seconds)")
        ax.set_ylabel(r"Concavity exponent $\delta$ ($I \approx \kappa q^\delta$)")
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j03_impact_exponent_by_horizon")
    return ("j_task3/j03_impact_exponent_by_horizon.png", "Group J: Fitted concavity exponent delta with 95% CIs across 0-60 s, real vs simulated")


def _plot_4_temp_vs_perm_impact(artifacts: dict[str, Any], eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2))
    for col_i, period in enumerate(("test", "stress")):
        pooled = eval_res["periods"][period]["pooled_by_q"]
        qs = [int(k) for k in sorted(pooled.keys(), key=int)]
        i0 = [pooled[str(q)]["horizons"]["0s"]["mean"] for q in qs]
        i60 = [pooled[str(q)]["horizons"]["60s"]["mean"] for q in qs]
        decay = [pooled[str(q)]["decay_60_over_0"] for q in qs]

        ax_top = axes[0, col_i]
        _style_axis(ax_top)
        if qs:
            ax_top.plot(qs, i0, "o--", color="#7f7f7f", lw=1.7, label="Immediate (h=0 s)")
            ax_top.plot(qs, i60, "s-", color=GAN_COLOR, lw=1.9, label="Permanent (h=60 s)")
            ax_top.set_xscale("log")
        ax_top.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax_top.set_title(f"{PERIOD_LABELS[period]}: Immediate vs 60 s Impact")
        ax_top.set_ylabel("Signed impact (ticks)")
        ax_top.legend(fontsize=8.2, frameon=False)

        ax_bot = axes[1, col_i]
        _style_axis(ax_bot)
        ok = [(q, d) for q, d in zip(qs, decay) if d is not None]
        if ok:
            ax_bot.plot([x[0] for x in ok], [x[1] for x in ok], "o-", color=GAN_COLOR, lw=1.8, label="Simulated $I_{60}/I_0$")
            ax_bot.set_xscale("log")
        emp = artifacts["empirical"].get(period)
        if emp is not None:
            r_pts = [
                (b["mean_abs_q"], b["decay_60_over_0"])
                for b in emp["by_bucket"].values()
                if b.get("validated") and b.get("decay_60_over_0") is not None and b.get("mean_abs_q") is not None
            ]
            if r_pts:
                ax_bot.plot([p[0] for p in r_pts], [p[1] for p in r_pts], "s--", color=REAL_COLOR, lw=1.5, label="Real $I_{60}/I_0$ (validated)")
        ax_bot.axhline(1.0, color="#666666", linestyle=":", lw=1.1)
        ax_bot.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax_bot.set_xlabel("Order size q (lots)")
        ax_bot.set_ylabel("Decay ratio $I_{60} / I_0$")
        ax_bot.legend(fontsize=8.2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j04_temp_vs_perm_impact")
    return ("j_task3/j04_temp_vs_perm_impact.png", "Group J: Temporary (0 s) vs permanent (60 s) impact and decay ratio I_60/I_0")


def _plot_5_buy_sell_symmetry(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        if runs:
            all_qs = sorted({int(q) for r in runs for q in r.get("aggregates", {}).get("by_side_q", {}).get("buy", {}).keys()})
            for hk, ls in (("0s", "--"), ("60s", "-")):
                b_y = [_mean_across_runs(runs, lambda r, q=str(q): r["aggregates"]["by_side_q"]["buy"].get(q, {}).get("horizons", {}).get(hk, {}).get("mean"))[0] for q in all_qs]
                s_y = [_mean_across_runs(runs, lambda r, q=str(q): r["aggregates"]["by_side_q"]["sell"].get(q, {}).get("horizons", {}).get(hk, {}).get("mean"))[0] for q in all_qs]
                ax.plot(all_qs, b_y, linestyle=ls, marker="o", ms=4, color="#2ca02c", lw=1.6, label=f"Buy ({hk})")
                ax.plot(all_qs, s_y, linestyle=ls, marker="v", ms=4, color=APRIL_COLOR, lw=1.6, label=f"Sell ({hk})")
            ax.set_xscale("log")
        ax.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax.set_title(f"{PERIOD_LABELS[period]}: Buy vs Sell Symmetry")
        ax.set_xlabel("Order size q (lots)")
        ax.set_ylabel("Signed impact (ticks)")
        ax.legend(fontsize=8, ncol=2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j05_buy_sell_symmetry")
    return ("j_task3/j05_buy_sell_symmetry.png", "Group J: Buy vs sell market-impact symmetry at h=0 s and h=60 s")


def _plot_6_impact_by_depth_tercile(artifacts: dict[str, Any], eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    hs = np.asarray(IMPACT_HORIZONS_S, dtype=np.float64)
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        t3 = eval_res["periods"][period]["tests"]["test_3_depth"]["by_horizon"]
        for terc in ("shallow", "medium", "deep"):
            sy = [t3[f"{h}s"][f"sim_{terc}"] for h in IMPACT_HORIZONS_S]
            ry = [t3[f"{h}s"][f"real_{terc}"] for h in IMPACT_HORIZONS_S]
            if any(v is not None for v in sy):
                ax.plot(hs, sy, "o-", color=DEPTH_COLORS[terc], lw=1.9, label=f"Sim {terc}")
            if any(v is not None for v in ry):
                ax.plot(hs, ry, "s--", color=DEPTH_COLORS[terc], lw=1.4, alpha=0.8, label=f"Real {terc}")
        ax.set_title(f"{PERIOD_LABELS[period]}: Impact by Opposite L1–5 Depth Tercile")
        ax.set_xlabel("Horizon h (seconds)")
        ax.set_ylabel("Mean signed impact (ticks)")
        ax.legend(fontsize=7.8, ncol=2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j06_impact_by_depth_tercile")
    return ("j_task3/j06_impact_by_depth_tercile.png", "Group J: Impact by opposite-side L1-5 depth tercile (shallow, medium, deep), real vs simulated")


def _plot_7_aggressive_vs_passive(eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    hs = np.asarray(IMPACT_HORIZONS_S, dtype=np.float64)
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        t2 = eval_res["periods"][period]["tests"]["test_2_aggressive_vs_passive"]["by_horizon"]
        for grp, col, lbl in (("aggressive", AGGR_COLOR, "Aggressive (q >= L1)"), ("passive", PASSIVE_COLOR, "Passive (q < 0.25 L1)")):
            sy = [t2[f"{h}s"][f"sim_{grp}"] for h in IMPACT_HORIZONS_S]
            ry = [t2[f"{h}s"][f"real_{grp}"] for h in IMPACT_HORIZONS_S]
            if any(v is not None for v in sy):
                ax.plot(hs, sy, "o-", color=col, lw=1.9, label=f"Sim {lbl}")
            if any(v is not None for v in ry):
                ax.plot(hs, ry, "s--", color=col, lw=1.4, alpha=0.85, label=f"Real {lbl}")
        ax.set_title(f"{PERIOD_LABELS[period]}: Aggressive vs Passive Orders")
        ax.set_xlabel("Horizon h (seconds)")
        ax.set_ylabel("Mean signed impact (ticks)")
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j07_aggressive_vs_passive")
    return ("j_task3/j07_aggressive_vs_passive.png", "Group J: Aggressive (q >= L1 queue) vs passive (q < 25% L1 queue) impact, real vs simulated")


def _plot_8_impact_by_regime(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    hs = np.asarray(IMPACT_HORIZONS_S, dtype=np.float64)
    reg_cfg = (("low_vol", "#1f77b4", "Low RV300"), ("mid_vol", "#ff7f0e", "Mid RV300"), ("high_vol", "#d62728", "High RV300"))
    vx_cfg = (("low_vstoxx", "#1f77b4", "Low VSTOXX"), ("mid_vstoxx", "#ff7f0e", "Mid VSTOXX"), ("high_vstoxx", "#d62728", "High VSTOXX"))

    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        for key, col, lbl in reg_cfg:
            ys = [_mean_across_runs(runs, lambda r, h=f"{h}s": r.get("aggregates", {}).get("by_rv_regime", {}).get(key, {}).get("horizons", {}).get(h, {}).get("mean"))[0] for h in IMPACT_HORIZONS_S]
            if any(v is not None for v in ys):
                ax.plot(hs, ys, "o-", color=col, lw=1.8, label=lbl)
        for key, col, lbl in vx_cfg:
            ys = [_mean_across_runs(runs, lambda r, h=f"{h}s": r.get("aggregates", {}).get("by_vstoxx_regime", {}).get(key, {}).get("horizons", {}).get(h, {}).get("mean"))[0] for h in IMPACT_HORIZONS_S]
            if any(v is not None for v in ys):
                ax.plot(hs, ys, "s--", color=col, lw=1.3, alpha=0.8, label=lbl)
        ax.set_title(f"{PERIOD_LABELS[period]}: Impact by Volatility / VSTOXX Regime")
        ax.set_xlabel("Horizon h (seconds)")
        ax.set_ylabel("Mean signed impact (ticks)")
        ax.legend(fontsize=7.8, ncol=2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j08_impact_by_regime")
    return ("j_task3/j08_impact_by_regime.png", "Group J: Simulated market impact across start-book RV300 and VSTOXX tercile regimes")


def _plot_9_book_response_heatmap(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    target_q = 50
    for ax, period in zip(axes, ("test", "stress")):
        runs = artifacts["sim_full"].get(period, [])
        mats = []
        used_q = target_q
        for r in runs:
            orders = r.get("orders", {})
            if f"buy_{target_q}" not in orders:
                avail = sorted({int(v["q"]) for v in orders.values()})
                if not avail:
                    continue
                used_q = avail[min(len(avail) // 2, len(avail) - 1)]
            per_side = []
            for s in ("buy", "sell"):
                k = f"{s}_{used_q}"
                if k in orders and "delta_opp_vol_31x10" in orders[k]:
                    opp = np.asarray(orders[k]["delta_opp_vol_31x10"], dtype=np.float64)  # (31, 10)
                    same = np.asarray(orders[k]["delta_same_vol_31x10"], dtype=np.float64)  # (31, 10)
                    # Stack opposite levels L10..L1 on top and same-side levels L1..L10 below -> (31, 20)
                    per_side.append(np.concatenate([opp[:, ::-1], same], axis=1))
            if per_side:
                mats.append(np.mean(per_side, axis=0))
        if mats:
            grid = np.mean(mats, axis=0).T  # (20, 31)
            vmax = float(np.nanpercentile(np.abs(grid), 98.0)) or 1.0
            im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper", extent=[0, 60, 20, 0])
            ax.axhline(10.0, color="#111111", lw=1.2, linestyle="--")
            ax.set_yticks([0.5, 4.5, 9.5, 10.5, 14.5, 19.5])
            ax.set_yticklabels(["Opp L10", "Opp L6", "Opp L1", "Same L1", "Same L5", "Same L10"])
            cbar = fig.colorbar(im, ax=ax, shrink=0.88)
            cbar.set_label(r"Mean $\Delta$ volume (lots)")
            ax.set_title(f"{PERIOD_LABELS[period]}: Book Volume Response (q={used_q})")
        else:
            ax.set_title(f"{PERIOD_LABELS[period]}: Book Response (no data)")
        ax.set_xlabel("Time after order (seconds)")

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j09_book_response_heatmap")
    return ("j_task3/j09_book_response_heatmap.png", "Group J: Book-response heatmap (levels L1-L10 opposite & same side vs time 0-60 s)")


def _plot_10_spread_response(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    t_s = np.arange(0, 62, 2, dtype=np.float64)
    sel_qs = (2, 10, 50, 100, 500)
    colors = plt.cm.plasma(np.linspace(0.1, 0.88, len(sel_qs)))

    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        for ci, q in enumerate(sel_qs):
            curves = []
            for r in runs:
                for s in ("buy", "sell"):
                    o = r.get("orders", {}).get(f"{s}_{q}")
                    if o and "spread_response_mean_all_steps" in o:
                        curves.append(np.asarray(o["spread_response_mean_all_steps"], dtype=np.float64))
            if curves:
                mean_c = np.mean(curves, axis=0)
                ls = "--" if q >= EXTRAPOLATION_MIN_Q else "-"
                ax.plot(t_s[: len(mean_c)], mean_c, color=colors[ci], linestyle=ls, lw=1.8, label=f"q={q}")
        ax.axhline(0.0, color="#444444", lw=1.0, linestyle=":")
        ax.set_title(f"{PERIOD_LABELS[period]}: Spread Response $\\Delta s(t)$")
        ax.set_xlabel("Time after order (seconds)")
        ax.set_ylabel("Mean spread change (ticks)")
        ax.legend(fontsize=8.2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j10_spread_response")
    return ("j_task3/j10_spread_response.png", "Group J: Mean spread response (with-order minus baseline) over 0-60 s by order size")


def _plot_11_impact_distribution(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        pq_path = runs[0].get("_parquet_path") if runs else None
        if pq_path and Path(pq_path).is_file():
            df = pd.read_parquet(pq_path, columns=["q", "impact_60s"])
            avail = sorted(df["q"].unique())
            pick = [q for q in (5, 20, 50, 200) if q in avail] or avail[:4]
            cols = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
            for ci, q in enumerate(pick):
                vals = df.loc[df["q"] == q, "impact_60s"].to_numpy(dtype=np.float64)
                lo, hi = np.percentile(vals, [1.0, 99.0])
                clipped = vals[(vals >= lo) & (vals <= hi)]
                ax.hist(clipped, bins=35, density=True, histtype="step", lw=1.8, color=cols[ci % len(cols)], label=f"q={q} (mean={vals.mean():+.2f})")
        ax.axvline(0.0, color="#333333", linestyle=":", lw=1.0)
        ax.set_title(f"{PERIOD_LABELS[period]}: Cross-Start Impact Distribution (60 s)")
        ax.set_xlabel("Per-start mean 60 s signed impact (ticks)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j11_impact_distribution")
    return ("j_task3/j11_impact_distribution.png", "Group J: Distribution of 60 s market impact across start books for representative order sizes")


def _plot_12_real_vs_sim_scatter(eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        cells = [c for c in eval_res["periods"][period]["tests"]["test_6_sim_vs_real"]["cells"] if c["horizon"] == "60s"]
        val_c = [c for c in cells if not c["extrapolation"] and c["sim_interp"] is not None and c["real_mean"] is not None]
        ext_c = [c for c in cells if c["extrapolation"] and c["sim_interp"] is not None and c["real_mean"] is not None]

        all_v: list[float] = []
        if val_c:
            rx = np.array([c["real_mean"] for c in val_c])
            sy = np.array([c["sim_interp"] for c in val_c])
            xerr = np.vstack([rx - np.array([c["real_ci_low"] for c in val_c]), np.array([c["real_ci_high"] for c in val_c]) - rx])
            ax.errorbar(rx, sy, xerr=np.maximum(xerr, 0.0), fmt="o", color=GAN_COLOR, capsize=3, ms=6, label="Validated (n>=200, <100)")
            for c in val_c:
                ax.annotate(c["bucket"], (c["real_mean"], c["sim_interp"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
            all_v.extend(rx.tolist() + sy.tolist())
        if ext_c:
            rx = np.array([c["real_mean"] for c in ext_c])
            sy = np.array([c["sim_interp"] for c in ext_c])
            ax.scatter(rx, sy, marker="x", color=APRIL_COLOR, s=45, label="Extrapolation (100+ or n<200)")
            for c in ext_c:
                ax.annotate(c["bucket"], (c["real_mean"], c["sim_interp"]), textcoords="offset points", xytext=(5, -8), fontsize=7.5, color=APRIL_COLOR)
            all_v.extend(rx.tolist() + sy.tolist())

        if all_v:
            lo, hi = min(0.0, min(all_v)), max(all_v) * 1.15
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="y = x")
        ax.set_title(f"{PERIOD_LABELS[period]}: Real vs Simulated 60 s Impact")
        ax.set_xlabel("Real 60 s impact (ticks, with 95% day-boot CI)")
        ax.set_ylabel("Simulated 60 s impact (ticks)")
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j12_real_vs_sim_scatter")
    return ("j_task3/j12_real_vs_sim_scatter.png", "Group J: Real vs simulated 60 s impact scatter by size bucket (validated vs extrapolation)")


def _plot_13_execution_cost_per_lot(eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        pooled = eval_res["periods"][period]["pooled_by_q"]
        qs = [int(k) for k in sorted(pooled.keys(), key=int)]
        if qs:
            vwap = [pooled[str(q)].get("exec_cost_mean_ticks") for q in qs]
            i0_per_lot = [(pooled[str(q)]["horizons"]["0s"]["mean"] or 0.0) / q for q in qs]
            i60_per_lot = [(pooled[str(q)]["horizons"]["60s"]["mean"] or 0.0) / q for q in qs]
            ax.plot(qs, vwap, "o-", color=REAL_COLOR, lw=1.8, label="VWAP slippage vs pre-mid (ticks/lot)")
            ax.plot(qs, i0_per_lot, "s--", color="#7f7f7f", lw=1.5, label="Immediate $I_0 / q$ (ticks/lot)")
            ax.plot(qs, i60_per_lot, "^-", color=GAN_COLOR, lw=1.7, label="60 s $I_{60} / q$ (ticks/lot)")
            ax.set_xscale("log")
        ax.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax.set_title(f"{PERIOD_LABELS[period]}: Execution Cost & Impact per Lot")
        ax.set_xlabel("Order size q (lots)")
        ax.set_ylabel("Ticks per lot")
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j13_execution_cost_per_lot")
    return ("j_task3/j13_execution_cost_per_lot.png", "Group J: Mechanical VWAP execution cost and impact per lot vs order size")


def _plot_14_crisis_vs_calm(artifacts: dict[str, Any], eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    june_q = eval_res["periods"]["test"]["pooled_by_q"]
    april_q = eval_res["periods"]["stress"]["pooled_by_q"]
    qs = [int(k) for k in sorted(set(june_q) | set(april_q), key=int)]

    ax0 = axes[0]
    _style_axis(ax0)
    if qs:
        j60 = [june_q[str(q)]["horizons"]["60s"]["mean"] if str(q) in june_q else np.nan for q in qs]
        a60 = [april_q[str(q)]["horizons"]["60s"]["mean"] if str(q) in april_q else np.nan for q in qs]
        ax0.plot(qs, j60, "o-", color=GAN_COLOR, lw=1.9, label="Sim June test (60 s)")
        ax0.plot(qs, a60, "s-", color=APRIL_COLOR, lw=1.9, label="Sim April stress (60 s)")
        ax0.set_xscale("log")
    for period, col, lbl in (("test", "#0c4a7a", "Real June (60 s)"), ("stress", "#8b0000", "Real April (60 s)")):
        emp = artifacts["empirical"].get(period)
        if emp:
            pts = [
                (b["mean_abs_q"], b["horizons"]["60s"]["mean"])
                for b in emp["by_bucket"].values()
                if b.get("validated") and b.get("mean_abs_q") and b["horizons"]["60s"]["mean"] is not None
            ]
            if pts:
                ax0.plot([p[0] for p in pts], [p[1] for p in pts], "x--", color=col, lw=1.4, ms=6, label=lbl)
    ax0.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
    ax0.set_title("Crisis (April) vs Calm (June): 60 s Impact")
    ax0.set_xlabel("Order size q (lots)")
    ax0.set_ylabel("Signed 60 s impact (ticks)")
    ax0.legend(fontsize=8, frameon=False)

    ax1 = axes[1]
    _style_axis(ax1)
    common_qs = [int(k) for k in sorted(set(june_q) & set(april_q), key=int)]
    if common_qs:
        for hk, col, ls in (("0s", "#7f7f7f", "--"), ("10s", KNN_COLOR, "-."), ("60s", APRIL_COLOR, "-")):
            ratios = []
            valid_qs = []
            for q in common_qs:
                jm = june_q[str(q)]["horizons"][hk]["mean"]
                am = april_q[str(q)]["horizons"][hk]["mean"]
                if jm is not None and am is not None and abs(jm) > 1e-4:
                    valid_qs.append(q)
                    ratios.append(am / jm)
            if valid_qs:
                ax1.plot(valid_qs, ratios, linestyle=ls, marker="o", ms=4, color=col, lw=1.8, label=f"Sim April/June ({hk})")
        ax1.set_xscale("log")
    ax1.axhline(1.0, color="#333333", linestyle=":", lw=1.2)
    ax1.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
    ax1.set_title("April / June Impact Ratio by Size")
    ax1.set_xlabel("Order size q (lots)")
    ax1.set_ylabel(r"$I_{\mathrm{April}} / I_{\mathrm{June}}$")
    ax1.legend(fontsize=8.2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j14_crisis_vs_calm")
    return ("j_task3/j14_crisis_vs_calm.png", "Group J: Crisis (April stress) vs calm (June test) impact curves and ratio")


def _plot_15_seed_robustness(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        for ri, r in enumerate(runs):
            by_q = r.get("aggregates", {}).get("by_q", {})
            qs = [int(k) for k in sorted(by_q.keys(), key=int)]
            ys = [by_q[str(q)]["horizons"]["60s"]["mean"] for q in qs]
            seed = r.get("meta", {}).get("seed", ri)
            ax.plot(qs, ys, "o-", color=SEED_COLORS[ri % len(SEED_COLORS)], lw=1.8, ms=4.5, label=f"Seed s{seed} (60 s)")
        if runs:
            ax.set_xscale("log")
        ax.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax.set_title(f"{PERIOD_LABELS[period]}: Cross-Seed Robustness (60 s)")
        ax.set_xlabel("Order size q (lots)")
        ax.set_ylabel("Signed 60 s impact (ticks)")
        ax.legend(fontsize=8.5, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j15_seed_robustness")
    return ("j_task3/j15_seed_robustness.png", "Group J: Seed robustness of 60 s market-impact curves across 3 training seeds")


def _plot_16_book_only_vs_full(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.0))
    for col_i, period in enumerate(("test", "stress")):
        f_runs = artifacts["sim_full"].get(period, [])
        b_runs = artifacts["sim_bookonly"].get(period, [])
        f_pool = _seed_pooled_by_q(f_runs)
        b_pool = _seed_pooled_by_q(b_runs)
        qs = [int(k) for k in sorted(set(f_pool) & set(b_pool), key=int)]

        ax_top = axes[0, col_i]
        _style_axis(ax_top)
        if qs:
            fy = [f_pool[str(q)]["horizons"]["60s"]["mean"] for q in qs]
            by = [b_pool[str(q)]["horizons"]["60s"]["mean"] for q in qs]
            ax_top.plot(qs, fy, "o-", color=GAN_COLOR, lw=1.9, label="Full injection (book + flow)")
            ax_top.plot(qs, by, "s--", color=BOOKONLY_COLOR, lw=1.8, label="Book-only injection (F unchanged)")
            ax_top.set_xscale("log")
        ax_top.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax_top.set_title(f"{PERIOD_LABELS[period]}: Full vs Book-Only (60 s)")
        ax_top.set_ylabel("Signed 60 s impact (ticks)")
        ax_top.legend(fontsize=8, frameon=False)

        ax_bot = axes[1, col_i]
        _style_axis(ax_bot)
        if qs:
            diff = [(f_pool[str(q)]["horizons"]["60s"]["mean"] or 0.0) - (b_pool[str(q)]["horizons"]["60s"]["mean"] or 0.0) for q in qs]
            ax_bot.plot(qs, diff, "^-", color=KNN_COLOR, lw=1.8, label="Flow-channel effect (Full − Book-only)")
            ax_bot.set_xscale("log")
        ax_bot.axhline(0.0, color="#444444", linestyle=":", lw=1.1)
        ax_bot.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.2)
        ax_bot.set_xlabel("Order size q (lots)")
        ax_bot.set_ylabel(r"$I_{\mathrm{full}} - I_{\mathrm{book\text{-}only}}$ (ticks)")
        ax_bot.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j16_book_only_vs_full")
    return ("j_task3/j16_book_only_vs_full.png", "Group J: Full vs book-only injection curves and flow-conditioning contribution")


def _plot_17_event_support_bars(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), sharey=True)
    labels = [b[0] for b in EMPIRICAL_SIZE_BUCKETS]
    x = np.arange(len(labels))
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        emp = artifacts["empirical"].get(period)
        if emp is not None:
            counts = [int(emp["by_bucket"].get(lbl, {}).get("n_events", 0)) for lbl in labels]
            for i, (lbl, lo, _) in enumerate(EMPIRICAL_SIZE_BUCKETS):
                c = counts[i]
                extrap = (c < MIN_VALIDATED_REAL_EVENTS) or (lo >= EXTRAPOLATION_MIN_Q)
                ax.bar(
                    x[i],
                    max(c, 0),
                    color=RANGE_COLOR if extrap else GAN_COLOR,
                    edgecolor="#222222",
                    hatch="///" if extrap else None,
                    alpha=0.85,
                )
                if c > 0:
                    ax.text(x[i], c * 1.12, f"{c:,}", ha="center", va="bottom", fontsize=7.2, rotation=25)
            ax.set_yscale("log")
        ax.axhline(MIN_VALIDATED_REAL_EVENTS, color=APRIL_COLOR, linestyle="--", lw=1.3, label="200-event validation floor")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25)
        ax.set_title(f"{PERIOD_LABELS[period]}: Real 2 s Event Support by Bucket")
        ax.set_xlabel("Signed-volume bucket |Q| (lots)")
        ax.set_ylabel("Event count (log scale)")
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j17_event_support_bars")
    return ("j_task3/j17_event_support_bars.png", "Group J: Real event counts per size bucket with 200-event validation line (extrapolation hatched)")


def _plot_18_out_of_range_map(eval_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True)
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        oor = eval_res["periods"][period]["oor_by_q"]
        qs = [int(k) for k in sorted(oor.keys(), key=int)]
        if qs:
            sp_p95 = [oor[str(q)]["spread_pct_p95"] for q in qs]
            sp_m = [oor[str(q)]["spread_pct_mean"] for q in qs]
            l1_m = [oor[str(q)]["l1_vol_pct_mean"] for q in qs]
            sv_m = [oor[str(q)]["abs_signed_vol_pct_mean"] for q in qs]
            cap_pct = [100.0 * oor[str(q)]["capped_share"] for q in qs]
            ax.plot(qs, sp_p95, "o-", color=APRIL_COLOR, lw=1.8, label="Injected spread (p95 train pct)")
            ax.plot(qs, sp_m, "s--", color=KNN_COLOR, lw=1.5, label="Injected spread (mean train pct)")
            ax.plot(qs, l1_m, "^-", color=GAN_COLOR, lw=1.6, label="Injected L1 vol (mean train pct)")
            ax.plot(qs, sv_m, "d:", color=REAL_COLOR, lw=1.5, label="Injected |signed_vol| (mean train pct)")
            if max(cap_pct) > 0:
                ax.plot(qs, cap_pct, "x-", color="#9467bd", lw=1.4, label="Capped at 10 levels (%)")
            ax.set_xscale("log")
        ax.axhspan(99.0, 100.5, color=APRIL_COLOR, alpha=0.14, label=">99th train percentile")
        ax.axvspan(EXTRAPOLATION_MIN_Q, 700, color=RANGE_COLOR, alpha=0.18)
        ax.set_ylim(-2, 103)
        ax.set_title(f"{PERIOD_LABELS[period]}: Injected Book Out-of-Range Map")
        ax.set_xlabel("Order size q (lots)")
        ax.set_ylabel("Training percentile (%)")
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j18_out_of_range_map")
    return ("j_task3/j18_out_of_range_map.png", "Group J: Out-of-range training percentiles of injected spread, L1 volume, and flow vs q")


def _plot_19_impact_by_tod(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    hs = np.asarray(IMPACT_HORIZONS_S, dtype=np.float64)
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        emp = artifacts["empirical"].get(period)
        for ti, (name, _, _) in enumerate(TOD_BUCKETS_LOCAL):
            col = TOD_COLORS[ti % len(TOD_COLORS)]
            sy = [_mean_across_runs(runs, lambda r, h=f"{h}s": r.get("aggregates", {}).get("by_tod", {}).get(name, {}).get("horizons", {}).get(h, {}).get("mean"))[0] for h in IMPACT_HORIZONS_S]
            if any(v is not None for v in sy):
                ax.plot(hs, sy, "o-", color=col, lw=1.8, label=f"Sim {name}")
            if emp is not None:
                ry = [emp.get("by_tod", {}).get(name, {}).get("horizons", {}).get(f"{h}s", {}).get("mean") for h in IMPACT_HORIZONS_S]
                if any(v is not None for v in ry):
                    ax.plot(hs, ry, "s--", color=col, lw=1.3, alpha=0.8, label=f"Real {name}")
        ax.set_title(f"{PERIOD_LABELS[period]}: Impact by Time of Day (CET/CEST)")
        ax.set_xlabel("Horizon h (seconds)")
        ax.set_ylabel("Mean signed impact (ticks)")
        ax.legend(fontsize=7.5, ncol=2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j19_impact_by_tod")
    return ("j_task3/j19_impact_by_tod.png", "Group J: Market impact grouped by Frankfurt wall-clock window (Open, Midday, US-open)")


def _plot_20_crn_path_pairs(artifacts: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    t_s = np.arange(0, 62, 2, dtype=np.float64)
    for ax, period in zip(axes, ("test", "stress")):
        _style_axis(ax)
        runs = artifacts["sim_full"].get(period, [])
        plotted = False
        if runs:
            crn = runs[0].get("crn_example_pairs", {})
            rep = crn.get("rep_start")
            cand_keys = [k for k in ("buy_50", "buy_20", "buy_100", "buy_10") if k in crn]
            if not cand_keys:
                cand_keys = [k for k in crn.keys() if k.startswith("buy_")]
            if rep and cand_keys:
                k_use = cand_keys[0]
                w_entry = crn[k_use]
                init_mid = float(rep["init_mid"])
                base_m = np.asarray(rep["base_mids"], dtype=np.float64) - init_mid  # (K, 30)
                base_m = np.hstack([np.zeros((len(base_m), 1)), base_m])  # (K, 31)
                inj_0 = float(w_entry["init_mid_injected"]) - init_mid
                with_m = np.asarray(w_entry["with_q_mids"], dtype=np.float64) - init_mid
                with_m = np.hstack([np.full((len(with_m), 1), inj_0), with_m])

                n_show = min(20, len(base_m))
                for pi in range(n_show):
                    ax.plot(t_s[: base_m.shape[1]], base_m[pi], color="#999999", lw=0.65, alpha=0.45)
                    ax.plot(t_s[: with_m.shape[1]], with_m[pi], color=GAN_COLOR, lw=0.65, alpha=0.45)
                mean_gap = (with_m - base_m).mean(axis=0)
                ax.plot(t_s[: base_m.shape[1]], base_m.mean(axis=0), color=REAL_COLOR, lw=2.0, linestyle="--", label="Baseline mean")
                ax.plot(t_s[: with_m.shape[1]], with_m.mean(axis=0), color=GAN_COLOR, lw=2.0, label=f"With order mean ({k_use})")
                ax.plot(t_s[: len(mean_gap)], mean_gap, color=APRIL_COLOR, lw=2.3, label="Mean CRN gap (with − base)")
                ax.set_title(f"{PERIOD_LABELS[period]}: CRN Path Pairs ({rep['day']}, {k_use}, {n_show} pairs)")
                plotted = True
        if not plotted:
            ax.set_title(f"{PERIOD_LABELS[period]}: CRN Path Pairs (no data)")
        ax.axhline(0.0, color="#333333", linestyle=":", lw=0.9)
        ax.set_xlabel("Time after order (seconds)")
        ax.set_ylabel("Mid-price change from pre-order mid (ticks)")
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir / "j20_crn_path_pairs")
    return ("j_task3/j20_crn_path_pairs.png", "Group J: With-order vs baseline CRN path pairs (20 matched noise draws + bold mean gap)")


def generate_all_impact_figures(
    artifacts: dict[str, Any],
    eval_res: dict[str, Any],
    fig_dir: Path,
) -> list[tuple[str, str]]:
    """Render all 20 Task 3 / Group J figures (300 dpi PNG + PDF) into `fig_dir`."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        _plot_1_impact_curves_by_size(artifacts, eval_res, fig_dir),
        _plot_2_impact_vs_size_loglog(artifacts, eval_res, fig_dir),
        _plot_3_impact_exponent_by_horizon(eval_res, fig_dir),
        _plot_4_temp_vs_perm_impact(artifacts, eval_res, fig_dir),
        _plot_5_buy_sell_symmetry(artifacts, fig_dir),
        _plot_6_impact_by_depth_tercile(artifacts, eval_res, fig_dir),
        _plot_7_aggressive_vs_passive(eval_res, fig_dir),
        _plot_8_impact_by_regime(artifacts, fig_dir),
        _plot_9_book_response_heatmap(artifacts, fig_dir),
        _plot_10_spread_response(artifacts, fig_dir),
        _plot_11_impact_distribution(artifacts, fig_dir),
        _plot_12_real_vs_sim_scatter(eval_res, fig_dir),
        _plot_13_execution_cost_per_lot(eval_res, fig_dir),
        _plot_14_crisis_vs_calm(artifacts, eval_res, fig_dir),
        _plot_15_seed_robustness(artifacts, fig_dir),
        _plot_16_book_only_vs_full(artifacts, fig_dir),
        _plot_17_event_support_bars(artifacts, fig_dir),
        _plot_18_out_of_range_map(eval_res, fig_dir),
        _plot_19_impact_by_tod(artifacts, fig_dir),
        _plot_20_crn_path_pairs(artifacts, fig_dir),
    ]
    return entries


# ---------------------------------------------------------------------------
# Markdown report builder
# ---------------------------------------------------------------------------


def build_impact_markdown(
    artifacts: dict[str, Any],
    eval_res: dict[str, Any],
) -> str:
    """Format Tests 1-9, 64 s drift recheck, and out-of-range diagnostics as Markdown."""
    lines: list[str] = [
        "# Market-Impact Experiment Report (Task 3)",
        "",
        "- **Clock & horizons**: 2 s snapshot grid; horizons `h = 0, 2, 6, 10, 30, 60 s` (steps `0, 1, 3, 5, 15, 30`).",
        "- **Simulated sizes**: `q = 1, 2, 5, 10, 20, 50, 100, 200, 500` lots, buy and sell, paired with baseline via common random numbers (CRN).",
        "- **Extrapolation rule**: buckets at `q >= 100` lots or with `< 200` real events are marked as **extrapolation** and excluded from the real-vs-simulated validation pass rule.",
        "",
        "## 1. Summary of Tests 1–9",
        "",
        "| # | Test | June test | April stress | Notes |",
        "| ---: | --- | --- | --- | --- |",
    ]

    jt = eval_res["periods"]["test"]["tests"]
    at = eval_res["periods"]["stress"]["tests"]
    t7 = eval_res["test_7_calm_vs_crisis"]

    def _badge(val: bool | None) -> str:
        if val is None:
            return "—"
        return "PASS" if val else "FAIL"

    j_d60 = jt["test_1_concavity"]["by_horizon"]["60s"]["sim_delta"]
    a_d60 = at["test_1_concavity"]["by_horizon"]["60s"]["sim_delta"]
    lines.append(
        f"| 1 | Concavity ($\\delta < 1$, 95% CI $< 1$) | {_badge(jt['test_1_concavity']['pass'])} ($\\delta_{{60}}={_fmt(j_d60, 3)}$) "
        f"| {_badge(at['test_1_concavity']['pass'])} ($\\delta_{{60}}={_fmt(a_d60, 3)}$) | Log-log OLS across $q$, start-clustered bootstrap CI |"
    )
    lines.append(
        f"| 2 | Aggressive > Passive (every $h$) | {_badge(jt['test_2_aggressive_vs_passive']['pass'])} "
        f"| {_badge(at['test_2_aggressive_vs_passive']['pass'])} | $q \\ge L_1$ vs $q < 0.25 L_1$ |"
    )
    lines.append(
        f"| 3 | Depth (deep < shallow, every $h$) | {_badge(jt['test_3_depth']['pass'])} "
        f"| {_badge(at['test_3_depth']['pass'])} | Opposite-side L1–5 depth terciles |"
    )
    lines.append(
        f"| 4 | Decay ($I_{{60}}/I_0$) | Reported (sim={_fmt(jt['test_4_decay']['sim_median_decay_core'], 2)}, real={_fmt(jt['test_4_decay']['real_median_decay_validated'], 2)}) "
        f"| Reported (sim={_fmt(at['test_4_decay']['sim_median_decay_core'], 2)}, real={_fmt(at['test_4_decay']['real_median_decay_validated'], 2)}) | Core median ratio vs validated real buckets |"
    )
    lines.append(
        f"| 5 | Buy/Sell symmetry | {_badge(jt['test_5_symmetry']['pass'])} (med rel={_fmt(jt['test_5_symmetry']['median_rel_diff_q_ge_5'], 3)}) "
        f"| {_badge(at['test_5_symmetry']['pass'])} (med rel={_fmt(at['test_5_symmetry']['median_rel_diff_q_ge_5'], 3)}) | Median relative diff for $q \\ge 5$ |"
    )
    j6 = jt["test_6_sim_vs_real"]
    a6 = at["test_6_sim_vs_real"]
    lines.append(
        f"| 6 | Sim inside real 95% band ($n \\ge 200$) | {_badge(j6['pass'])} ({j6['n_inside_band']}/{j6['n_validated_cells']}) "
        f"| {_badge(a6['pass'])} ({a6['n_inside_band']}/{a6['n_validated_cells']}) | Validated buckets only ($<100$ lots, $n \\ge 200$) |"
    )
    lines.append(
        f"| 7 | Crisis > Calm (April > June) | — | {_badge(t7['pass'])} (sim ratio={_fmt(t7['sim_median_ratio_60s'], 2)}, real={_fmt(t7['real_median_ratio_60s_validated'], 2)}) | Median $I_{{\\mathrm{{April}}}}/I_{{\\mathrm{{June}}}}$ at 60 s |"
    )
    lines.append(
        f"| 8 | Seed stability (3 seeds) | {_badge(jt['test_8_seed_stability']['pass'])} (n={jt['test_8_seed_stability']['n_seeds']}, med CV={_fmt(jt['test_8_seed_stability']['median_cv'], 3)}) "
        f"| {_badge(at['test_8_seed_stability']['pass'])} (n={at['test_8_seed_stability']['n_seeds']}, med CV={_fmt(at['test_8_seed_stability']['median_cv'], 3)}) | Cross-seed CV across $(q, h)$ |"
    )
    lines.append(
        f"| 9 | Book-only share (60 s) | Reported (tot={_fmt(jt['test_9_book_only']['median_book_only_share_60s'], 2)}, dyn={_fmt(jt['test_9_book_only']['median_book_only_post_reaction_share_60s'], 2)}) "
        f"| Reported (tot={_fmt(at['test_9_book_only']['median_book_only_share_60s'], 2)}, dyn={_fmt(at['test_9_book_only']['median_book_only_post_reaction_share_60s'], 2)}) | Total $I_{{\\mathrm{{bo}}}}/I_{{\\mathrm{{full}}}}$ and post-step share |"
    )
    lines.append("")

    # Section 2: Concavity by horizon
    lines.append("## 2. Concavity Exponents by Horizon (Test 1)")
    lines.append("")
    lines.append("| Period | Horizon | Sim $\\delta$ (95% CI) | Sim $\\delta$ ($q<100$) | Real $\\delta$ (95% CI) | Pass |")
    lines.append("| --- | ---: | --- | ---: | --- | --- |")
    for period in ("test", "stress"):
        t1 = eval_res["periods"][period]["tests"]["test_1_concavity"]["by_horizon"]
        for h in IMPACT_HORIZONS_S:
            hk = f"{h}s"
            r = t1[hk]
            s_str = f"{_fmt(r['sim_delta'], 3)} [{_fmt(r['sim_ci_low'], 3)}, {_fmt(r['sim_ci_high'], 3)}]"
            r_str = f"{_fmt(r['real_delta'], 3)} [{_fmt(r['real_ci_low'], 3)}, {_fmt(r['real_ci_high'], 3)}]"
            lines.append(
                f"| {PERIOD_LABELS[period]} | {hk} | {s_str} | {_fmt(r['sim_delta_core_lt100'], 3)} | {r_str} | {_badge(r['pass'])} |"
            )
    lines.append("")

    # Section 3: Simulated vs Real by Bucket (60 s & 0 s)
    lines.append("## 3. Simulated vs Real Impact by Size Bucket (Test 6, 60 s)")
    lines.append("")
    lines.append("| Period | Bucket | Real $n$ | Mean $|Q|$ | Real 60 s (95% CI) | Sim 60 s (interp) | In Band | Tag |")
    lines.append("| --- | --- | ---: | ---: | --- | ---: | --- | --- |")
    for period in ("test", "stress"):
        for c in eval_res["periods"][period]["tests"]["test_6_sim_vs_real"]["cells"]:
            if c["horizon"] != "60s":
                continue
            tag = "**Extrapolation**" if c["extrapolation"] else "Validated"
            r_ci = f"{_fmt(c['real_mean'], 4, True)} [{_fmt(c['real_ci_low'], 4, True)}, {_fmt(c['real_ci_high'], 4, True)}]"
            lines.append(
                f"| {PERIOD_LABELS[period]} | {c['bucket']} | {c['n_events']:,} | {_fmt(c['mean_abs_q'], 1)} "
                f"| {r_ci} | {_fmt(c['sim_interp'], 4, True)} | {'Yes' if c['inside_95_band'] else 'No'} | {tag} |"
            )
    lines.append("")

    # Section 4: Out-of-Range Injection Log
    lines.append("## 4. Out-of-Range Book & Flow Percentiles After Injection")
    lines.append("")
    lines.append("| Period | Size $q$ | Capped (%) | Spread mean pct | Spread p95 pct | Spread >p99 (%) | L1 vol mean pct | $|Q|$ >p99 (%) | Tag |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for period in ("test", "stress"):
        oor = eval_res["periods"][period]["oor_by_q"]
        for qs in sorted(oor.keys(), key=int):
            e = oor[qs]
            tag = "**Extrapolation**" if e["extrapolation"] else "Core"
            lines.append(
                f"| {PERIOD_LABELS[period]} | {e['q']} | {_fmt(100.0 * e['capped_share'], 2)} "
                f"| {_fmt(e['spread_pct_mean'], 1)} | {_fmt(e['spread_pct_p95'], 1)} "
                f"| {_fmt(100.0 * e['spread_gt_p99_share'], 2)} | {_fmt(e['l1_vol_pct_mean'], 1)} "
                f"| {_fmt(100.0 * e['abs_signed_vol_gt_p99_share'], 2)} | {tag} |"
            )
    lines.append("")

    # Section 5: 64 s Drift Recheck
    lines.append("## 5. 64 s Rollout Drift Recheck (from `eval_best.json`)")
    lines.append("")
    lines.append("| Run | Period | Ret mean (real / gen) | Ret std ratio (gen/real) | Depth drift (end/start) | Spread drift (end/start) | Blow-up (%) | Proj rate (%) |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for rn, rec in eval_res.get("drift_64s_recheck", {}).items():
        if not rec.get("found"):
            lines.append(f"| `{rn}` | — | eval JSON not found | — | — | — | — | — |")
            continue
        for period in ("test", "stress"):
            d = rec.get(period, {})
            rm = f"{_fmt(d.get('ret_real_mean'), 3, True)} / {_fmt(d.get('ret_gen_mean'), 3, True)}"
            bu = 100.0 * d["blowup_rate"] if d.get("blowup_rate") is not None else None
            pr = 100.0 * d["projection_rate"] if d.get("projection_rate") is not None else None
            lines.append(
                f"| `{rn}` | {PERIOD_LABELS[period]} | {rm} | {_fmt(d.get('ret_std_ratio'), 3)} "
                f"| {_fmt(d.get('depth_drift_ratio'), 3)} | {_fmt(d.get('spread_drift_ratio'), 3)} "
                f"| {_fmt(bu, 2)} | {_fmt(pr, 2)} |"
            )
    lines.append("")

    # Section 6: Optional trade-level check
    has_tl = any(artifacts["empirical"].get(p, {}).get("trade_level") for p in ("test", "stress"))
    if has_tl:
        lines.append("## 6. Trade-Level Empirical Check (`trades_table` + 0.5 s Mid)")
        lines.append("")
        lines.append("| Period | Bucket | 2 s Grid $n$ | 2 s Grid $I_{60}$ | Trade-Level $n$ | Trade-Level $I_{60}$ |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for period in ("test", "stress"):
            emp = artifacts["empirical"].get(period)
            if not emp or not emp.get("trade_level"):
                continue
            tl = emp["trade_level"]["by_bucket"]
            for lbl, _, _ in EMPIRICAL_SIZE_BUCKETS:
                g = emp["by_bucket"].get(lbl, {})
                t = tl.get(lbl, {})
                lines.append(
                    f"| {PERIOD_LABELS[period]} | {lbl} | {g.get('n_events', 0):,} "
                    f"| {_fmt(g.get('horizons', {}).get('60s', {}).get('mean'), 4, True)} "
                    f"| {t.get('n_events', 0):,} | {_fmt(t.get('horizons', {}).get('60s', {}).get('mean'), 4, True)} |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_impact_report(
    impact_dir: Path,
    *,
    report_dir: Path = cfg.REPO_ROOT / "reports",
    fig_dir: Path = cfg.REPO_ROOT / "figures" / "j_task3",
    eval_json_dir: Path = cfg.REPO_ROOT / "reports" / "json",
    update_index: bool = True,
) -> tuple[dict[str, Any], Path, Path, list[tuple[str, str]]]:
    """Evaluate Tests 1-9, write JSON & Markdown reports, and generate all 20 figures."""
    artifacts = discover_impact_artifacts(impact_dir)
    eval_res = evaluate_impact_tests(artifacts, eval_json_dir=eval_json_dir)

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "impact_report.json"
    md_path = report_dir / "impact_report.md"
    json_path.write_text(json.dumps(eval_res, indent=2) + "\n")
    md_path.write_text(build_impact_markdown(artifacts, eval_res))

    entries = generate_all_impact_figures(artifacts, eval_res, fig_dir)
    if update_index:
        index_entries = [(Path(fig_dir) / Path(rel).name, desc) for rel, desc in entries]
        update_figures_index(Path(fig_dir).parent / "INDEX.md", "Group J: Market-Impact Experiment (Task 3)", index_entries)

    return eval_res, json_path, md_path, entries


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate market-impact Tests 1-9, write report, and plot Group J figures.")
    ap.add_argument("--impact-dir", type=Path, default=cfg.OUT_DIR / "impact")
    ap.add_argument("--report-dir", type=Path, default=cfg.REPO_ROOT / "reports")
    ap.add_argument("--fig-dir", type=Path, default=cfg.REPO_ROOT / "figures" / "j_task3")
    ap.add_argument("--eval-json-dir", type=Path, default=cfg.REPO_ROOT / "reports" / "json")
    ap.add_argument("--no-index", action="store_true", help="Do not update figures/INDEX.md.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    eval_res, json_path, md_path, entries = run_impact_report(
        args.impact_dir,
        report_dir=args.report_dir,
        fig_dir=args.fig_dir,
        eval_json_dir=args.eval_json_dir,
        update_index=not args.no_index,
    )
    print(f"[impact_report] saved report -> {json_path}, {md_path}", flush=True)
    print(f"[impact_report] saved {len(entries)} figures -> {args.fig_dir}", flush=True)
    for period in ("test", "stress"):
        p_t = eval_res["periods"][period]["tests"]
        print(
            f"  {PERIOD_LABELS[period]:<12} | T1={p_t['test_1_concavity']['pass']} "
            f"| T2={p_t['test_2_aggressive_vs_passive']['pass']} "
            f"| T3={p_t['test_3_depth']['pass']} "
            f"| T5={p_t['test_5_symmetry']['pass']} "
            f"| T6={p_t['test_6_sim_vs_real']['n_inside_band']}/{p_t['test_6_sim_vs_real']['n_validated_cells']} "
            f"| T8={p_t['test_8_seed_stability']['pass']}",
            flush=True,
        )
    print(f"  April>June  | T7={eval_res['test_7_calm_vs_crisis']['pass']}", flush=True)


if __name__ == "__main__":
    main()
