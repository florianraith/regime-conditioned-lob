"""Publication-grade figure suite for the 6-month Eurex FESX LOB GAN evaluation.

Produces PNG (300 dpi) + vector PDF figures into `figures/{group}/` and updates `figures/INDEX.md`.
All groups share one colour palette (real = black, GAN = blue, k-NN = orange) and report June
test and April stress separately across the three training seeds of the main 2 s model
(`sample6m_2s_markov_cn0p05_flowfix`, Split A).

Subcommands:
  cache           Build reusable rollout/one-step caches in `figures/cache/`
  gen-vs-real     Group A: generated vs real diagnostics (16 figures)
  direction       Group B: price direction (B1) and trade direction (B2 if available)
  report          Group C: summary figures from evaluation reports (10 figures, no model needed)
  real            Group D: real-market reference curves and empirical impact (8 figures, no model needed)
  drift           Group E: 1-hour volatility drift diagnosis and frozen-RV feedback test (5 figures)
  failure         Group F: failure modes by day, stress decile, extrapolation, calibration, horizon (5 figures)
  price-formation Group G: microstructure price-formation checks ahead of impact (4 figures)
  task1           Group H: trade-direction agreement figures (requires Task 1 output)
  task2           Group I: real-vs-fake classifier figures (delegates to discriminator_test)
  task3           Group J: market-impact figures (delegates to impact_report)
  task4           Group K: GAN-R regime-control figures (requires Task 4 outputs)
  combined        Group L: cross-task figures (requires Tasks 3 and 4)
  all             Run cache (if needed) and generate Groups A-G

CLI:
  uv run python -m lobgen.lobgan.plot_results all
  uv run python -m lobgen.lobgan.plot_results report
  uv run python -m lobgen.lobgan.plot_results real
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS, sample_window_ns
from lobgen.common.context import build_day_context, mid_change, mid_price
from lobgen.common.metrics import (
    compute_block_regimes,
    crps_empirical,
    evaluate_64s_blocks,
    evaluate_probabilistic_forecast,
    interval_coverage,
    ks_distance,
    spread_shares,
    volume_change_corr_matrix,
)
from lobgen.common.transforms import (
    GANTransform,
    L,
    STATE_ASK_VOL,
    STATE_BID_VOL,
    STATE_SPREAD,
    STATE_VOL,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_COL_NAMES,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_STATE,
    TARGET_VOL,
    extract_book_state,
    extract_flow,
    project_target,
)
from lobgen.lobgan.baselines import (
    GaussianVAR1Baseline,
    KNNAnalogBaseline,
    PersistenceBaseline,
    sample_fixed_pairs,
)
from lobgen.lobgan.dataset import DayArrays, load_day_arrays
from lobgen.lobgan.evaluate import load_ema_checkpoint
from lobgen.lobgan.model import make_gan_step_sampler
from lobgen.lobgan.report_extras import (
    GAN_COLOR,
    KNN_COLOR,
    RANGE_COLOR,
    REAL_COLOR,
    SEASONALITY_BUCKETS,
    SEED_COLORS,
    SIGNATURE_INTERVALS_S,
    TARGET_BAND_COLOR,
    _save_fig,
    _style_axis,
    update_figures_index,
)
from lobgen.lobgan.simulate import RolloutStarts, run_rollouts, sample_rollout_starts

# Consistent secondary palette across all figure groups
PERSIST_COLOR = "#7f7f7f"
VAR_COLOR = "#2ca02c"
APRIL_COLOR = "#d62728"
FROZEN_RV_COLOR = "#9467bd"
GOOD_COLOR = "#2ca02c"
WARN_COLOR = "#f0ad4e"
POOR_COLOR = "#d62728"

MAIN_CONFIG_2S = "sample6m_2s_markov_cn0p05_flowfix"
DEFAULT_SPLIT = "A"
DEFAULT_RES = "2s"

DEFAULT_FIG_ROOT = cfg.REPO_ROOT / "figures"
DEFAULT_CACHE_DIR = DEFAULT_FIG_ROOT / "cache"
DEFAULT_REPORT_DIR = cfg.REPO_ROOT / "reports"
DEFAULT_JSON_DIR = DEFAULT_REPORT_DIR / "json"
DEFAULT_RUNS_DIR = cfg.OUT_DIR / "lobgan" / "runs"
DEFAULT_IMPACT_DIR = cfg.OUT_DIR / "impact"

# Flow column indices inside 45-d target Y = [dm, S, F]
_FLOW_N_UPD = TARGET_FLOW.start + 0
_FLOW_N_TRD = TARGET_FLOW.start + 1
_FLOW_SIGNED_VOL = TARGET_FLOW.start + 2
_FLOW_OFI_1 = TARGET_FLOW.start + 3
_FLOW_OFI_10 = TARGET_FLOW.start + 4

# Context indices inside 8-d raw_ctx
_CTX_RV300 = 0
_CTX_RV600 = 1
_CTX_VX_LEVEL = 5
_CTX_VX_VALID = 7

# Canonical |r| ACF lags in seconds (matches evaluate_stylized_facts)
ABS_ACF_LAGS_S: tuple[int, ...] = (2, 4, 10, 20, 40, 60, 120, 300, 600)

# Real signed-volume buckets (matches Task 3 empirical impact buckets)
IMPLICIT_SIZE_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1", 1, 1),
    ("2-4", 2, 4),
    ("5-9", 5, 9),
    ("10-24", 10, 24),
    ("25-49", 25, 49),
    ("50-99", 50, 99),
    ("100+", 100, None),
)

# 30-minute UTC bucket boundaries covering 07:30-15:00 UTC (15 bins)
UTC_30M_EDGES: tuple[float, ...] = tuple(7.5 + 0.5 * i for i in range(16))


# ---------------------------------------------------------------------------
# Generic helpers: stats, discovery, styling
# ---------------------------------------------------------------------------


def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    v = float(np.corrcoef(x, y)[0, 1])
    return v if np.isfinite(v) else 0.0


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    v = float(spearmanr(x, y).statistic)
    return v if np.isfinite(v) else 0.0


def _period_label(period: str) -> str:
    return "June Test" if period == "test" else "April Stress"


def discover_main_runs(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    *,
    config_name: str = MAIN_CONFIG_2S,
    split: str = DEFAULT_SPLIT,
) -> list[Path]:
    """Return sorted run directories for `config_name` and `split` containing `best.pt`."""
    pattern = f"{config_name}_split{split}_s*"
    found: list[tuple[int, Path]] = []
    for p in sorted(runs_dir.glob(pattern)):
        if not (p / "best.pt").is_file() or not (p / "transform.json").is_file():
            continue
        m = re.search(r"_s(\d+)_", p.name)
        seed = int(m.group(1)) if m else 0
        found.append((seed, p))
    found.sort(key=lambda t: (t[0], t[1].name))
    return [p for _, p in found]


def load_eval_jsons(json_dir: Path = DEFAULT_JSON_DIR) -> list[tuple[Path, dict[str, Any]]]:
    """Load all `*_eval_best.json` evaluation payloads sorted by filename."""
    return [(p, json.loads(p.read_text())) for p in sorted(json_dir.glob("*_eval_best.json"))]


def find_main_eval_jsons(
    json_dir: Path = DEFAULT_JSON_DIR,
    *,
    config_name: str = MAIN_CONFIG_2S,
    split: str = DEFAULT_SPLIT,
    res: str = DEFAULT_RES,
) -> list[dict[str, Any]]:
    """Return evaluation JSONs for the main model sorted by training seed."""
    out = []
    for _, d in load_eval_jsons(json_dir):
        m = d.get("meta", {})
        if m.get("split") == split and m.get("res") == res and m.get("config_name") == config_name:
            out.append(d)
    out.sort(key=lambda d: int(d["meta"].get("seed", 0)))
    return out


def _infer_run_family(stem: str, meta: dict[str, Any]) -> str:
    """Assign a human-readable model family label from run filename and metadata."""
    cfg_name = meta.get("config_name") or ""
    use_hist = bool(meta.get("model_config", {}).get("use_history", False))
    s = f"{stem} {cfg_name}".lower()
    if "gapz" in s:
        return "GRU + cn0.05 + flowfix + gapz"
    if "noctx" in s and "flowfix" in s:
        return "Markov + cn0.05 + flowfix (no ctx)"
    if "noflow" in s and "flowfix" in s:
        return "Markov + cn0.05 + flowfix (no flow)"
    if "noctx" in s:
        return "Markov (no ctx)"
    if "noflow" in s:
        return "Markov (no flow)"
    if "cn0p02" in s:
        return "Markov + cn0.02 + flowfix"
    if "cn0p1" in s:
        return "Markov + cn0.10 + flowfix"
    if "cn0p05" in s and "flowfix" in s and not use_hist:
        return "Markov + cn0.05 + flowfix (main)"
    if "cn0p05" in s and "flowfix" in s and use_hist:
        return "GRU + cn0.05 + flowfix"
    if "cn0p05" in s:
        return "Markov + cn0.05"
    if "flowfix" in s:
        return "Markov + flowfix (cn0)"
    if not use_hist or "markov" in s:
        return "Markov (cn0)"
    return "GRU (baseline)"


def _infer_cond_noise(stem: str, meta: dict[str, Any]) -> float:
    """Infer condition-noise standard deviation from run filename or config name."""
    s = f"{stem} {meta.get('config_name') or ''}".lower()
    m = re.search(r"cn(\d+)p(\d+)", s)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    return 0.0


# ---------------------------------------------------------------------------
# Report parser (Group C): matches Markdown report tables and optional florian_data.json
# ---------------------------------------------------------------------------


def _parse_float(cell: str) -> float | None:
    s = cell.replace("**", "").strip().rstrip("%")
    if not s or s in ("-", "n/a", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _split_md_row(line: str) -> list[str]:
    """Split a Markdown table row on `|` delimiters outside inline code backticks."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    for ch in s:
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
        elif ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def _parse_md_table(lines: list[str], section_prefix: str) -> list[dict[str, str]]:
    """Parse the first GitHub-style Markdown table under `section_prefix` into row dicts."""
    in_sec = False
    headers: list[str] | None = None
    rows: list[dict[str, str]] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            if in_sec:
                break
            in_sec = stripped.startswith(section_prefix)
            continue
        if not in_sec:
            continue
        if not stripped.startswith("|"):
            if headers is not None and rows:
                break
            continue
        cells = _split_md_row(stripped)
        if headers is None:
            headers = cells
            continue
        if all(set(c) <= {"-", ":", " "} for c in cells):
            continue
        if len(cells) == len(headers):
            rows.append(dict(zip(headers, cells, strict=True)))
    return rows


def parse_baselines_from_markdown(md_path: Path) -> dict[str, dict[str, Any]]:
    """Extract Persistence, Gaussian VAR(1), and k-NN rows from Tables 1 and 2 of an eval report."""
    if not md_path.is_file():
        return {}
    lines = md_path.read_text().splitlines()
    t1 = _parse_md_table(lines, "## 1.")
    t2 = _parse_md_table(lines, "## 2.")

    out: dict[str, dict[str, Any]] = {}
    for row in t1:
        name = row.get("Model", "").strip()
        if name.startswith("LOB GAN"):
            continue
        out.setdefault(name, {})
        out[name]["val_score"] = _parse_float(row.get("Val Score", ""))
        out[name]["test_dm_ks"] = _parse_float(row.get("Test `dm` KS", ""))
        out[name]["test_spread_ks"] = _parse_float(row.get("Test `spread` KS", ""))
        out[name]["test_dv_a1_ks"] = _parse_float(row.get("Test `dv_a1` KS", ""))
        out[name]["rollout_proj_pct"] = _parse_float(row.get("Rollout Proj %", ""))
        out[name]["rollout_invalid_pct"] = _parse_float(row.get("Rollout Invalid %", ""))

    for row in t2:
        name = row.get("Model", "").strip()
        if name.startswith("LOB GAN"):
            continue
        out.setdefault(name, {})
        out[name]["price_ks"] = _parse_float(row.get("Price KS", ""))
        out[name]["price_w1"] = _parse_float(row.get("Price W1", ""))
        out[name]["vol_ks"] = _parse_float(row.get("Vol KS", ""))
        out[name]["vol_w1"] = _parse_float(row.get("Vol W1", ""))
        out[name]["ret_64s_ks"] = _parse_float(row.get("64s Ret KS", ""))
        out[name]["abs_acf_mae"] = _parse_float(row.get("`|r|` ACF MAE", ""))
        crps_parts = [p.strip() for p in row.get("CRPS 2s / 10s / 60s", "").split("/")]
        if len(crps_parts) == 3:
            out[name]["crps_2s"] = _parse_float(crps_parts[0])
            out[name]["crps_10s"] = _parse_float(crps_parts[1])
            out[name]["crps_60s"] = _parse_float(crps_parts[2])
        cov_parts = [p.strip() for p in row.get("Cov80 2s / 10s / 60s", "").split("/")]
        if len(cov_parts) == 3:
            out[name]["cov80_2s"] = _parse_float(cov_parts[0])
            out[name]["cov80_10s"] = _parse_float(cov_parts[1])
            out[name]["cov80_60s"] = _parse_float(cov_parts[2])
    return out


def collect_report_records(
    json_dir: Path = DEFAULT_JSON_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    florian_data_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, dict[str, Any]]]]:
    """Build unified per-run records and per-(split, res) baseline tables from repo reports.

    If `florian_data_path` is provided and exists, it is read for cross-checking while keeping
    identical field names.
    """
    del florian_data_path  # JSON + Markdown reports are the primary canonical source in this repo
    records: list[dict[str, Any]] = []
    baselines_by_sr: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    main_baseline_keys: set[tuple[str, str]] = set()

    for json_path, d in load_eval_jsons(json_dir):
        meta = d["meta"]
        stem = json_path.stem.replace("_eval_best", "")
        split = str(meta["split"])
        res = str(meta["res"])
        seed = int(meta.get("seed", 0))
        test = d["test"]
        stress = d.get("stress")
        lh = test.get("long_horizon", {})

        def _std_ratio(h_name: str) -> float | None:
            hr = lh.get(h_name, {}).get("horizon_return", {})
            r_std = hr.get("real_std")
            g_std = hr.get("gen_std")
            if r_std and g_std is not None and r_std > 0:
                return float(g_std / r_std)
            return None

        w = cfg.block_steps(res)
        ret_key = f"ret_{w}" if f"ret_{w}" in test["blocks_64s"]["returns"] else list(test["blocks_64s"]["returns"])[-1]
        h1 = lh.get("1h", {})
        h30 = lh.get("30min", {})

        rec: dict[str, Any] = {
            "stem": stem,
            "config_name": meta.get("config_name") or stem,
            "family": _infer_run_family(stem, meta),
            "cond_noise": _infer_cond_noise(stem, meta),
            "split": split,
            "res": res,
            "seed": seed,
            "best_step": int(meta.get("best_step", meta.get("step", 0))),
            "use_history": bool(meta.get("model_config", {}).get("use_history", False)),
            "discrete_flow": "flowfix" in stem.lower(),
            "val_score": float(d["val_checkpoint"]["score"]),
            "test_dm_ks": float(test["one_step"]["marginals"]["dm"]["ks"]),
            "test_spread_ks": float(test["one_step"]["marginals"]["spread"]["ks"]),
            "test_ntrd_ks": float(test["one_step"]["marginals"]["n_trd"]["ks"]),
            "test_dv_a1_ks": float(test["one_step"]["marginals"]["dv_ask_1"]["ks"]),
            "p_zero_real": float(test["one_step"]["zero_move"]["p_zero_real"]),
            "p_zero_gen": float(test["one_step"]["zero_move"]["p_zero_gen"]),
            "price_ks": float(test["blocks_64s"]["realism_table"]["price_realism"]["ks"]),
            "vol_ks": float(test["blocks_64s"]["realism_table"]["volume_realism"]["ks"]),
            "ret_64s_ks": float(test["blocks_64s"]["returns"][ret_key]["ks"]),
            "abs_acf_mae": float(test["blocks_64s"]["abs_ret_acf"]["mae"]),
            "crps_2s": float(test["forecast"]["2s"]["crps"]),
            "crps_10s": float(test["forecast"]["10s"]["crps"]),
            "crps_60s": float(test["forecast"]["60s"]["crps"]),
            "cov80_2s": float(test["forecast"]["2s"]["coverage_80"]),
            "cov80_10s": float(test["forecast"]["10s"]["coverage_80"]),
            "cov80_60s": float(test["forecast"]["60s"]["coverage_80"]),
            "rollout_proj_pct": 100.0 * float(test["book_validity"]["rollout_64s_projection_rate"]),
            "rollout_invalid_pct": 100.0 * float(test["book_validity"]["rollout_64s_invalid_rate"]),
            "std_ratio_64s": _std_ratio("64s"),
            "std_ratio_5min": _std_ratio("5min"),
            "std_ratio_30min": _std_ratio("30min"),
            "std_ratio_1h": _std_ratio("1h"),
            "depth_drift_30min": float(h30["drift"]["depth_ratio_gen_end_over_start"]) if h30 else None,
            "spread_drift_30min": float(h30["drift"]["spread_ratio_gen_end_over_start"]) if h30 else None,
            "depth_drift_1h": float(h1["drift"]["depth_ratio_gen_end_over_start"]) if h1 else None,
            "spread_drift_1h": float(h1["drift"]["spread_ratio_gen_end_over_start"]) if h1 else None,
            "price_ks_30min": float(h30["final_64s_realism_table"]["price_realism"]["ks"]) if h30 else None,
            "ms_per_block": float(d.get("cost", {}).get("ms_per_64s_block", float("nan"))),
            "test_month": (test.get("days") or ["?"])[0][:7],
        }
        if stress is not None:
            sh30 = stress.get("long_horizon", {}).get("30min", {})
            rec.update(
                {
                    "stress_dm_ks": float(stress["one_step"]["marginals"]["dm"]["ks"]),
                    "stress_spread_ks": float(stress["one_step"]["marginals"]["spread"]["ks"]),
                    "stress_price_ks": float(stress["blocks_64s"]["realism_table"]["price_realism"]["ks"]),
                    "stress_vol_ks": float(stress["blocks_64s"]["realism_table"]["volume_realism"]["ks"]),
                    "stress_crps_60s": float(stress["forecast"]["60s"]["crps"]),
                    "stress_cov80_60s": float(stress["forecast"]["60s"]["coverage_80"]),
                    "stress_price_ks_30min": (
                        float(sh30["final_64s_realism_table"]["price_realism"]["ks"]) if sh30 else None
                    ),
                    "stress_depth_drift_30min": (
                        float(sh30["drift"]["depth_ratio_gen_end_over_start"]) if sh30 else None
                    ),
                    "stress_spread_drift_30min": (
                        float(sh30["drift"]["spread_ratio_gen_end_over_start"]) if sh30 else None
                    ),
                }
            )
        records.append(rec)

        # Baselines are re-evaluated with each run's eval protocol (e.g. gapz used 2000x20 blocks
        # instead of 500x8), so take them from the main model's report to compare like with like.
        is_main = rec["config_name"] == f"sample6m_{res}_markov_cn0p05_flowfix"
        if (split, res) not in baselines_by_sr or (is_main and (split, res) not in main_baseline_keys):
            md_path = report_dir / json_path.name.replace(".json", ".md")
            parsed = parse_baselines_from_markdown(md_path)
            if parsed:
                baselines_by_sr[(split, res)] = parsed
                if is_main:
                    main_baseline_keys.add((split, res))

    return records, baselines_by_sr


# ---------------------------------------------------------------------------
# Canonical real-market stylized facts (shared identically by Groups A and D)
# ---------------------------------------------------------------------------


def compute_real_reference_facts(
    period_days: list[date],
    *,
    res: str = DEFAULT_RES,
    cache_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Compute canonical real stylized facts directly from snapshot grids.

    Both Group D (real data only) and Group A (generated vs real) consume this exact payload
    so every shared real curve matches identically across both groups.
    """
    if cache_path is not None and cache_path.is_file() and not force:
        return json.loads(cache_path.read_text())

    dt = cfg.step_s(res)
    w = cfg.block_steps(res)
    sig_per_day: dict[str, list[float]] = {f"{hs}s": [] for hs in SIGNATURE_INTERVALS_S}
    ask_per_day: list[np.ndarray] = []
    bid_per_day: list[np.ndarray] = []
    seas4_dm2: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in SEASONALITY_BUCKETS}
    seas4_sp: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in SEASONALITY_BUCKETS}
    seas4_dep: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in SEASONALITY_BUCKETS}
    seas30_dm2: list[list[np.ndarray]] = [[] for _ in range(len(UTC_30M_EDGES) - 1)]
    seas30_sp: list[list[np.ndarray]] = [[] for _ in range(len(UTC_30M_EDGES) - 1)]
    seas30_dep: list[list[np.ndarray]] = [[] for _ in range(len(UTC_30M_EDGES) - 1)]

    # Pooled arrays across days
    all_dm: list[np.ndarray] = []
    all_sp: list[np.ndarray] = []
    all_imb: list[np.ndarray] = []
    all_ofi1: list[np.ndarray] = []
    all_ofi10: list[np.ndarray] = []
    all_next_dm: list[np.ndarray] = []
    all_curr_ofi1: list[np.ndarray] = []
    vx_pts_level: list[np.ndarray] = []
    vx_pts_rv64: list[np.ndarray] = []
    vx_pts_sp64: list[np.ndarray] = []

    abs_lags_steps = [max(1, int(round(ls / dt))) for ls in ABS_ACF_LAGS_S]
    acf_x: dict[int, list[np.ndarray]] = {lag: [] for lag in abs_lags_steps}
    acf_y: dict[int, list[np.ndarray]] = {lag: [] for lag in abs_lags_steps}
    imb_x: dict[int, list[np.ndarray]] = {lag: [] for lag in range(1, 6)}
    imb_y: dict[int, list[np.ndarray]] = {lag: [] for lag in range(1, 6)}

    for day in period_days:
        df = pd.read_parquet(cfg.snapshot_path("fesx", res, day))
        vx_df = pd.read_parquet(cfg.snapshot_path("vstoxx_ctx", res, day))
        raw_ctx_full = build_day_context(df, vx_df, day, res)

        t_all = df["t_ns"].to_numpy(dtype=np.int64)
        t_lo, t_hi = sample_window_ns(day)
        mask = (t_all > t_lo) & (t_all <= t_hi)
        if not mask.any():
            continue

        mid_full = mid_price(df)
        dm = mid_change(mid_full)[mask]
        state = extract_book_state(df)[mask]
        flow = extract_flow(df)[mask]
        ctx = raw_ctx_full[mask]
        t_ns = t_all[mask]

        sp = state[:, STATE_SPREAD]
        ask_v = state[:, STATE_ASK_VOL]
        bid_v = state[:, STATE_BID_VOL]
        dep = state[:, STATE_VOL].sum(axis=1)
        ask_sum = ask_v.sum(axis=1)
        bid_sum = bid_v.sum(axis=1)
        imb = (ask_sum - bid_sum) / np.maximum(ask_sum + bid_sum, 1.0)
        ofi1 = np.sinh(flow[:, 3])
        ofi10 = np.sinh(flow[:, 4])

        all_dm.append(dm)
        all_sp.append(sp)
        all_imb.append(imb)
        all_ofi1.append(ofi1)
        all_ofi10.append(ofi10)
        all_curr_ofi1.append(ofi1[:-1])
        all_next_dm.append(dm[1:])

        # Signature plot per day
        cum = np.concatenate(([0.0], np.cumsum(dm)))
        n_steps = len(dm)
        for hs in SIGNATURE_INTERVALS_S:
            k = int(round(hs / dt))
            n_ch = n_steps // k if k >= 1 else 0
            if k >= 1 and n_ch >= 1:
                inc = cum[k : (n_ch + 1) * k : k] - cum[0 : n_ch * k : k]
                sig_per_day[f"{hs}s"].append(float(np.mean(inc * inc) / hs))

        # |r| ACF and imbalance ACF pooled across days (no cross-day pairing)
        abs_dm = np.abs(dm)
        for lag in abs_lags_steps:
            if lag < n_steps - 1:
                acf_x[lag].append(abs_dm[:-lag])
                acf_y[lag].append(abs_dm[lag:])
        for lag in range(1, 6):
            if lag < n_steps - 1:
                imb_x[lag].append(imb[:-lag])
                imb_y[lag].append(imb[lag:])

        # Depth profile
        ask_per_day.append(ask_v.mean(axis=0))
        bid_per_day.append(bid_v.mean(axis=0))

        # Seasonality (4 UTC buckets + 30-min buckets)
        hrs = ((t_ns // NS) % 86_400) / 3600.0
        dm2 = dm * dm
        for lbl, lo_h, hi_h in SEASONALITY_BUCKETS:
            m = (hrs >= lo_h) & (hrs < hi_h)
            if m.any():
                seas4_dm2[lbl].append(dm2[m])
                seas4_sp[lbl].append(sp[m])
                seas4_dep[lbl].append(dep[m])
        for bi in range(len(UTC_30M_EDGES) - 1):
            lo_h, hi_h = UTC_30M_EDGES[bi], UTC_30M_EDGES[bi + 1]
            m = (hrs >= lo_h) & (hrs < hi_h + (0.01 if bi == len(UTC_30M_EDGES) - 2 else 0.0))
            if m.any():
                seas30_dm2[bi].append(dm2[m])
                seas30_sp[bi].append(sp[m])
                seas30_dep[bi].append(dep[m])

        # Non-overlapping 64 s blocks for VSTOXX link
        n_blk = n_steps // w
        if n_blk >= 1:
            end = n_blk * w
            dm_blk = dm[:end].reshape(n_blk, w)
            sp_blk = sp[:end].reshape(n_blk, w)
            vx_start = ctx[:end:w, _CTX_VX_LEVEL]
            vx_ok = ctx[:end:w, _CTX_VX_VALID] > 0.5
            if vx_ok.any():
                vx_pts_level.append(vx_start[vx_ok])
                vx_pts_rv64.append(np.sqrt(np.sum(dm_blk[vx_ok] ** 2, axis=1)))
                vx_pts_sp64.append(sp_blk[vx_ok].mean(axis=1))

    # Assemble signature plot
    sig_out: dict[str, dict[str, float]] = {}
    for hs in SIGNATURE_INTERVALS_S:
        vals = sig_per_day[f"{hs}s"]
        arr_v = np.asarray(vals, dtype=np.float64)
        sig_out[f"{hs}s"] = {
            "rv_per_s": float(arr_v.mean()) if arr_v.size else 0.0,
            "day_min": float(arr_v.min()) if arr_v.size else 0.0,
            "day_max": float(arr_v.max()) if arr_v.size else 0.0,
            "day_q25": float(np.quantile(arr_v, 0.25)) if arr_v.size else 0.0,
            "day_q75": float(np.quantile(arr_v, 0.75)) if arr_v.size else 0.0,
        }

    # Assemble |r| ACF
    abs_acf_vals = [_safe_corrcoef(np.concatenate(acf_x[lag]), np.concatenate(acf_y[lag])) for lag in abs_lags_steps]

    # Assemble depth profile
    ask_mat = np.asarray(ask_per_day, dtype=np.float64)
    bid_mat = np.asarray(bid_per_day, dtype=np.float64)
    depth_out = {
        "ask_mean": ask_mat.mean(axis=0).tolist(),
        "ask_min": ask_mat.min(axis=0).tolist(),
        "ask_max": ask_mat.max(axis=0).tolist(),
        "bid_mean": bid_mat.mean(axis=0).tolist(),
        "bid_min": bid_mat.min(axis=0).tolist(),
        "bid_max": bid_mat.max(axis=0).tolist(),
    }

    # Assemble 4-bucket and 30-min seasonality
    seas4_out: dict[str, dict[str, float]] = {}
    for lbl, _, _ in SEASONALITY_BUCKETS:
        if seas4_dm2[lbl]:
            seas4_out[lbl] = {
                "vol_rms": float(np.sqrt(np.mean(np.concatenate(seas4_dm2[lbl])))),
                "spread_mean": float(np.mean(np.concatenate(seas4_sp[lbl]))),
                "depth_mean": float(np.mean(np.concatenate(seas4_dep[lbl]))),
            }
    seas30_centers: list[float] = []
    seas30_vol: list[float] = []
    seas30_spread: list[float] = []
    seas30_depth: list[float] = []
    for bi in range(len(UTC_30M_EDGES) - 1):
        if seas30_dm2[bi]:
            seas30_centers.append(0.5 * (UTC_30M_EDGES[bi] + UTC_30M_EDGES[bi + 1]))
            seas30_vol.append(float(np.sqrt(np.mean(np.concatenate(seas30_dm2[bi])))))
            seas30_spread.append(float(np.mean(np.concatenate(seas30_sp[bi]))))
            seas30_depth.append(float(np.mean(np.concatenate(seas30_dep[bi]))))

    # Assemble VSTOXX relationship (subsampled scatter + 10-bin summary + Spearman)
    vx_all = np.concatenate(vx_pts_level) if vx_pts_level else np.empty(0)
    rv_all = np.concatenate(vx_pts_rv64) if vx_pts_rv64 else np.empty(0)
    sp64_all = np.concatenate(vx_pts_sp64) if vx_pts_sp64 else np.empty(0)
    vx_bins_x, vx_bins_rv, vx_bins_sp = [], [], []
    if len(vx_all) >= 20:
        qs = np.unique(np.quantile(vx_all, np.linspace(0.0, 1.0, 11)))
        for qi in range(len(qs) - 1):
            hi_cmp = vx_all <= qs[qi + 1] if qi == len(qs) - 2 else vx_all < qs[qi + 1]
            m = (vx_all >= qs[qi]) & hi_cmp
            if m.sum() >= 3:
                vx_bins_x.append(float(vx_all[m].mean()))
                vx_bins_rv.append(float(rv_all[m].mean()))
                vx_bins_sp.append(float(sp64_all[m].mean()))

    # Spread shares
    sp_cat = np.concatenate(all_sp)
    sp_shares = spread_shares(sp_cat)

    # Order flow: imbalance ACF, OFI-return correlation, binned OFI -> next dm
    imb_acf_vals = [_safe_corrcoef(np.concatenate(imb_x[lag]), np.concatenate(imb_y[lag])) for lag in range(1, 6)]
    dm_cat = np.concatenate(all_dm)
    ofi1_cat = np.concatenate(all_ofi1)
    ofi10_cat = np.concatenate(all_ofi10)
    curr_ofi1 = np.concatenate(all_curr_ofi1)
    next_dm = np.concatenate(all_next_dm)

    ofi_corr = {
        "ofi1_dm_lag0": _safe_corrcoef(ofi1_cat, dm_cat),
        "ofi10_dm_lag0": _safe_corrcoef(ofi10_cat, dm_cat),
        "ofi1_dm_lead1": _safe_corrcoef(curr_ofi1, next_dm),
    }

    # Binned OFI_1 vs next dm (10 quantile bins on non-zero/all steps)
    ofi_bin_x, ofi_bin_y, ofi_bin_se = [], [], []
    if len(curr_ofi1) >= 20:
        edges = np.unique(np.quantile(curr_ofi1, np.linspace(0.01, 0.99, 13)))
        for bi in range(len(edges) - 1):
            hi_cmp = curr_ofi1 <= edges[bi + 1] if bi == len(edges) - 2 else curr_ofi1 < edges[bi + 1]
            m = (curr_ofi1 >= edges[bi]) & hi_cmp
            if m.sum() >= 10:
                ofi_bin_x.append(float(curr_ofi1[m].mean()))
                ofi_bin_y.append(float(next_dm[m].mean()))
                ofi_bin_se.append(float(next_dm[m].std() / np.sqrt(m.sum())))

    payload = {
        "n_days": len(period_days),
        "days": [d.isoformat() for d in period_days],
        "res": res,
        "signature_plot": sig_out,
        "abs_return_acf": {
            "lags_s": [float(ls) for ls in ABS_ACF_LAGS_S],
            "values": abs_acf_vals,
        },
        "depth_profile": depth_out,
        "intraday_4": seas4_out,
        "intraday_30m": {
            "centers_h": seas30_centers,
            "vol_rms": seas30_vol,
            "spread_mean": seas30_spread,
            "depth_mean": seas30_depth,
        },
        "vstoxx": {
            "n_valid": int(len(vx_all)),
            "spearman_vx_rv": _safe_spearman(vx_all, rv_all),
            "spearman_vx_spread": _safe_spearman(vx_all, sp64_all),
            "bin_vx": vx_bins_x,
            "bin_rv64": vx_bins_rv,
            "bin_spread": vx_bins_sp,
            "sample_vx": vx_all[:: max(1, len(vx_all) // 1500)].tolist(),
            "sample_rv64": rv_all[:: max(1, len(rv_all) // 1500)].tolist(),
        },
        "spread_shares": sp_shares,
        "imbalance_acf": {"lags": [1, 2, 3, 4, 5], "values": imb_acf_vals},
        "ofi_return_corr": ofi_corr,
        "ofi_binned_next_dm": {"x": ofi_bin_x, "y": ofi_bin_y, "se": ofi_bin_se},
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Sample cache builder (`figures/cache/{run}_{period}.npz`)
# ---------------------------------------------------------------------------


def _select_fan_starts(
    day_arrays: list[DayArrays],
    *,
    period: str,
    res: str,
    h_long: int,
) -> tuple[RolloutStarts, list[dict[str, Any]]]:
    """Select deterministic representative start books for fan charts.

    For June test: one calm start (10th-percentile trailing rv_300 in midday) and one busy
    start (95th-percentile trailing rv_300 during active session).
    For April stress: one peak-stress start (95th-percentile trailing rv_300).
    """
    w = cfg.block_steps(res)
    dt = cfg.step_s(res)
    k_600 = int(round(600.0 / dt))
    cands: list[tuple[int, int, float, float, float]] = []
    for di, arr in enumerate(day_arrays):
        max_t = len(arr) - h_long - 1
        if max_t < w - 1:
            continue
        # Subsample every 30 steps (~1 min) for fast candidate selection
        for t in range(w - 1, max_t + 1, 30):
            hr = float(((arr.t_ns[t] // NS) % 86_400) / 3600.0)
            rv300 = float(arr.raw_ctx[t, _CTX_RV300])
            vx = float(arr.raw_ctx[t, _CTX_VX_LEVEL])
            cands.append((di, t, hr, rv300, vx))

    rvs = np.array([c[3] for c in cands], dtype=np.float64)
    chosen: list[tuple[str, str, tuple[int, int, float, float, float]]] = []
    if period == "test":
        # Calm: midday (09:30-12:30 UTC) closest to 10th percentile of rv_300
        q10 = float(np.quantile(rvs, 0.10))
        midday = [c for c in cands if 9.5 <= c[2] <= 12.5] or cands
        calm = min(midday, key=lambda c: abs(c[3] - q10))
        chosen.append(("calm", "Calm June (p10 rv_300, midday)", calm))
        # Busy: active window (13:00-14:00 UTC US-open) closest to 95th percentile of rv_300
        q95 = float(np.quantile(rvs, 0.95))
        active = [c for c in cands if 13.0 <= c[2] <= 14.0] or cands
        busy = min(active, key=lambda c: abs(c[3] - q95))
        chosen.append(("busy", "Busy June (p95 rv_300, US open)", busy))
    else:
        q95 = float(np.quantile(rvs, 0.95))
        april = min(cands, key=lambda c: abs(c[3] - q95))
        chosen.append(("april", "April Crisis (p95 rv_300)", april))

    m = len(chosen)
    day_indices = np.empty(m, dtype=np.int64)
    start_t = np.empty(m, dtype=np.int64)
    init_mid = np.empty(m, dtype=np.float64)
    init_t_ns = np.empty(m, dtype=np.int64)
    init_hist_norm = np.empty((m, w, 45), dtype=np.float32)
    init_raw_ctx = np.empty((m, 8), dtype=np.float64)
    init_trailing_dm = np.empty((m, k_600), dtype=np.float64)
    real_future = np.empty((m, h_long, 45), dtype=np.float64)
    exog_raw_ctx = np.empty((m, h_long, 8), dtype=np.float64)
    meta_list: list[dict[str, Any]] = []

    for i, (key, title, (di, t, hr, rv300, vx)) in enumerate(chosen):
        arr = day_arrays[di]
        day_indices[i] = di
        start_t[i] = t
        init_mid[i] = arr.mid[t]
        init_t_ns[i] = arr.t_ns[t]
        init_hist_norm[i] = arr.norm_step[t - w + 1 : t + 1]
        init_raw_ctx[i] = arr.raw_ctx[t]
        init_trailing_dm[i] = arr.trailing_dm(t, k_600)
        real_future[i] = arr.raw_step[t + 1 : t + 1 + h_long]
        exog_raw_ctx[i] = arr.raw_ctx[t + 1 : t + 1 + h_long]
        hh = int(hr)
        mm = int(round((hr - hh) * 60))
        meta_list.append(
            {
                "key": key,
                "title": title,
                "day": arr.day.isoformat(),
                "utc": f"{hh:02d}:{mm:02d}",
                "rv_300": round(rv300, 3),
                "vstoxx": round(vx, 2),
            }
        )

    starts = RolloutStarts(
        day_indices=day_indices,
        start_t=start_t,
        init_mid=init_mid,
        init_t_ns=init_t_ns,
        init_hist_norm=init_hist_norm,
        init_raw_ctx=init_raw_ctx,
        init_trailing_dm=init_trailing_dm,
        real_future=real_future,
        exog_raw_ctx=exog_raw_ctx,
    )
    return starts, meta_list


def _compute_pit_values(y_true: np.ndarray, y_samples: np.ndarray, seed: int = 0) -> np.ndarray:
    """Randomised PIT values in [0, 1] for discrete/continuous targets against conditional draws (N, M)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
    x = np.asarray(y_samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    below = np.mean(x < y, axis=1)
    equal = np.mean(x == y, axis=1)
    return (below + rng.uniform(0.0, 1.0, size=len(below)) * equal).astype(np.float32)


def build_model_cache(
    run_dir: Path,
    period: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    n_pairs: int = 20_000,
    n_pit_contexts: int = 1_000,
    n_pit_samples: int = 64,
    n_starts_64s: int = 4_000,
    n_paths_64s: int = 64,
    n_starts_1h: int = 800,
    n_fan_paths: int = 100,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Run one trained checkpoint on `period` ('test' or 'stress') and save compact `.npz` cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{run_dir.name}_{period}.npz"
    if out_path.is_file() and not force:
        print(f"[cache] reusing {out_path.name}")
        return out_path

    t0 = time.perf_counter()
    ema, tf, meta, dev = load_ema_checkpoint(run_dir, device=device)
    split = meta["split"]
    res = meta["res"]
    dt = cfg.step_s(res)
    w = cfg.block_steps(res)
    h_1h = int(round(3600.0 / dt))
    step_fn = make_gan_step_sampler(ema, tf, dev)

    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    period_days = sp[period]
    day_arrs = [load_day_arrays(d, res, tf) for d in period_days]

    p_offset = 0 if period == "test" else 500
    print(f"[cache] {run_dir.name} ({period}, {len(day_arrs)}d, device={dev})...")

    # 1. One-step pairs (20,000)
    pairs = sample_fixed_pairs(day_arrs, n_pairs=n_pairs, history_steps=w, seed=seed + p_offset + 20)
    rng_os = np.random.default_rng(seed + p_offset)
    raw_os = step_fn(pairs["state_norm"], pairs["flow_norm"], pairs["hist_norm"], pairs["ctx_norm"], rng_os)
    proj_os, _, _ = project_target(raw_os, prev_mid=pairs["prev_mid"])

    # 2. Conditional PIT & conditional dv variance (n_pit_contexts x n_pit_samples)
    n_c = min(n_pit_contexts, len(pairs["state_norm"]))
    s_rep = np.repeat(pairs["state_norm"][:n_c], n_pit_samples, axis=0)
    f_rep = np.repeat(pairs["flow_norm"][:n_c], n_pit_samples, axis=0)
    h_rep = np.repeat(pairs["hist_norm"][:n_c], n_pit_samples, axis=0)
    c_rep = np.repeat(pairs["ctx_norm"][:n_c], n_pit_samples, axis=0)
    pm_rep = np.repeat(pairs["prev_mid"][:n_c], n_pit_samples, axis=0)
    rng_pit = np.random.default_rng(seed + p_offset + 5)
    pit_raw = step_fn(s_rep, f_rep, h_rep, c_rep, rng_pit)
    pit_proj, _, _ = project_target(pit_raw, prev_mid=pm_rep)
    pit_3d = pit_proj.reshape(n_c, n_pit_samples, 45)
    prev_vol = pairs["prev_raw_state"][:n_c, STATE_VOL]
    real_next = pairs["real_next_raw"][:n_c]
    pit_dm = _compute_pit_values(real_next[:, TARGET_DM], pit_3d[:, :, TARGET_DM], seed=seed + 11)
    pit_dv_a1 = _compute_pit_values(
        real_next[:, TARGET_ASK_VOL.start] - prev_vol[:, 0],
        pit_3d[:, :, TARGET_ASK_VOL.start] - prev_vol[:, 0:1],
        seed=seed + 12,
    )
    pit_dv_b1 = _compute_pit_values(
        real_next[:, TARGET_BID_VOL.start] - prev_vol[:, L],
        pit_3d[:, :, TARGET_BID_VOL.start] - prev_vol[:, L : L + 1],
        seed=seed + 13,
    )
    cond_dv_var = np.mean(np.var(pit_3d[:, :, TARGET_VOL], axis=1), axis=0)

    # 3. 64 s blocks (4,000 starts x 64 paths)
    starts_64 = sample_rollout_starts(
        day_arrs, n_starts=n_starts_64s, horizon_steps=w, res=res, seed=seed + p_offset + 30
    )
    roll_64 = run_rollouts(starts_64, step_fn, tf, res=res, n_paths=n_paths_64s, seed=seed + p_offset + 2)
    b64_gen_cum_dm = np.cumsum(roll_64.paths[:, :, :, TARGET_DM], axis=2).astype(np.float32)

    # 4. 1 h rollouts (800 starts x 1 path, with ctx trace and per-column projection tracking)
    starts_1h = sample_rollout_starts(
        day_arrs,
        n_starts=n_starts_1h,
        horizon_steps=h_1h,
        res=res,
        seed=seed + p_offset + 100,
        include_exog_future_ctx=True,
    )
    roll_1h = run_rollouts(
        starts_1h,
        step_fn,
        tf,
        res=res,
        n_paths=1,
        seed=seed + p_offset + 101,
        return_ctx_trace=True,
        track_per_col_projection=True,
    )
    # Optional feedback-loop diagnostic: identical starts & seed with rv_300/rv_600 frozen at start values
    roll_1h_frozen = run_rollouts(
        starts_1h,
        step_fn,
        tf,
        res=res,
        n_paths=1,
        seed=seed + p_offset + 101,
        freeze_rv=True,
    )

    # 5. Fan charts (100 paths x 64 s and 1 h for selected starts)
    fan_starts, fan_meta = _select_fan_starts(day_arrs, period=period, res=res, h_long=h_1h)
    fan_roll = run_rollouts(fan_starts, step_fn, tf, res=res, n_paths=n_fan_paths, seed=seed + p_offset + 200)
    fan_real_mids = fan_starts.init_mid[:, None] + np.cumsum(fan_starts.real_future[:, :, TARGET_DM], axis=1)

    np.savez_compressed(
        out_path,
        meta_json=np.array(json.dumps({"run": run_dir.name, "period": period, "seed": meta["seed"], "res": res, "split": split})),
        fan_meta_json=np.array(json.dumps(fan_meta)),
        os_prev_state=pairs["prev_raw_state"].astype(np.float32),
        os_real_next=pairs["real_next_raw"].astype(np.float32),
        os_gen_next=proj_os.astype(np.float32),
        pit_dm=pit_dm,
        pit_dv_ask1=pit_dv_a1,
        pit_dv_bid1=pit_dv_b1,
        cond_dv_var=cond_dv_var.astype(np.float64),
        b64_real_future=starts_64.real_future.astype(np.float32),
        b64_gen_path0=roll_64.paths[:, 0].astype(np.float32),
        b64_gen_cum_dm=b64_gen_cum_dm,
        b64_init_raw_ctx=starts_64.init_raw_ctx.astype(np.float32),
        b64_init_t_ns=starts_64.init_t_ns.astype(np.int64),
        b64_day_indices=starts_64.day_indices.astype(np.int32),
        h1_real_dm=starts_1h.real_future[:, :, TARGET_DM].astype(np.float32),
        h1_gen_dm=roll_1h.paths[:, 0, :, TARGET_DM].astype(np.float32),
        h1_frozen_gen_dm=roll_1h_frozen.paths[:, 0, :, TARGET_DM].astype(np.float32),
        h1_real_spread=starts_1h.real_future[:, :, TARGET_SPREAD].astype(np.float32),
        h1_gen_spread=roll_1h.paths[:, 0, :, TARGET_SPREAD].astype(np.float32),
        h1_real_depth=starts_1h.real_future[:, :, TARGET_VOL].sum(axis=-1).astype(np.float32),
        h1_gen_depth=roll_1h.paths[:, 0, :, TARGET_VOL].sum(axis=-1).astype(np.float32),
        h1_real_rv300=starts_1h.exog_raw_ctx[:, :, _CTX_RV300].astype(np.float32),
        h1_gen_rv300=roll_1h.raw_ctx_trace[:, 0, :, _CTX_RV300].astype(np.float32),
        h1_start_t_ns=starts_1h.init_t_ns.astype(np.int64),
        h1_per_col_adjusted=roll_1h.per_col_adjusted.astype(np.int64),
        h1_n_proj_steps=np.int64(roll_1h.projection_stats.n_steps),
        h1_n_invalid_books=np.int64(roll_1h.projection_stats.n_invalid_books),
        fan_init_mid=fan_starts.init_mid.astype(np.float64),
        fan_real_mids_1h=fan_real_mids.astype(np.float32),
        fan_gen_mids_1h=fan_roll.mids.astype(np.float32),
    )
    print(f"[cache] wrote {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")
    return out_path


def build_knn_cache(
    tf: GANTransform,
    period: str,
    *,
    split: str = DEFAULT_SPLIT,
    res: str = DEFAULT_RES,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    n_pairs: int = 20_000,
    n_pit_contexts: int = 1_000,
    n_starts_64s: int = 4_000,
    n_paths_64s: int = 64,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Build matched k-NN (and VAR(1) / Persistence forecast) reference cache on the exact same starts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"knn_split{split}_{res}_{period}.npz"
    if out_path.is_file() and not force:
        print(f"[cache] reusing {out_path.name}")
        return out_path

    t0 = time.perf_counter()
    w = cfg.block_steps(res)
    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    train_arrs = [load_day_arrays(d, res, tf) for d in sp["train"]]
    day_arrs = [load_day_arrays(d, res, tf) for d in sp[period]]

    knn = KNNAnalogBaseline.fit(train_arrs, k=50, max_bank_size=50_000, seed=0)
    var1 = GaussianVAR1Baseline.fit(train_arrs, tf)
    pers = PersistenceBaseline(tf)

    p_offset = 0 if period == "test" else 500
    print(f"[cache] k-NN + baselines ({period}, {len(day_arrs)}d)...")

    pairs = sample_fixed_pairs(day_arrs, n_pairs=n_pairs, history_steps=w, seed=seed + p_offset + 20)
    rng_os = np.random.default_rng(seed + p_offset)
    raw_os = knn.sample_step(pairs["state_norm"], pairs["flow_norm"], pairs["hist_norm"], pairs["ctx_norm"], rng_os)
    proj_os, _, _ = project_target(raw_os, prev_mid=pairs["prev_mid"])

    n_c = min(n_pit_contexts, len(pairs["state_norm"]))
    cond_dv_var_knn = knn.conditional_dv_variance(
        pairs["state_norm"][:n_c], pairs["flow_norm"][:n_c], pairs["ctx_norm"][:n_c]
    )

    starts_64 = sample_rollout_starts(
        day_arrs, n_starts=n_starts_64s, horizon_steps=w, res=res, seed=seed + p_offset + 30
    )
    roll_knn = run_rollouts(starts_64, knn.sample_step, tf, res=res, n_paths=n_paths_64s, seed=seed + p_offset + 2)
    knn_cum_dm = np.cumsum(roll_knn.paths[:, :, :, TARGET_DM], axis=2).astype(np.float32)

    # Multi-horizon probabilistic forecast for VAR(1) and Persistence on a 500-start subset
    n_fc = min(500, n_starts_64s)
    fc_starts = sample_rollout_starts(day_arrs, n_starts=n_fc, horizon_steps=w, res=res, seed=seed + p_offset + 40)
    roll_var = run_rollouts(fc_starts, var1.sample_step, tf, res=res, n_paths=64, seed=seed + p_offset + 3)
    roll_pers = run_rollouts(fc_starts, pers.sample_step, tf, res=res, n_paths=64, seed=seed + p_offset + 4)

    # Training-day direction base rates at 2, 10, 30, 60, 64 s
    dt = cfg.step_s(res)
    base_rates: dict[str, list[float]] = {}
    for hs in (2, 10, 30, 60, 64):
        k = int(round(hs / dt))
        diffs = []
        for arr in train_arrs:
            if len(arr) > k:
                diffs.append(arr.mid[k:] - arr.mid[:-k])
        d_all = np.concatenate(diffs)
        base_rates[f"{hs}s"] = [
            float(np.mean(d_all < 0)),
            float(np.mean(d_all == 0)),
            float(np.mean(d_all > 0)),
        ]

    np.savez_compressed(
        out_path,
        base_rates_json=np.array(json.dumps(base_rates)),
        os_prev_state=pairs["prev_raw_state"].astype(np.float32),
        os_real_next=pairs["real_next_raw"].astype(np.float32),
        os_gen_next=proj_os.astype(np.float32),
        cond_dv_var_knn=cond_dv_var_knn.astype(np.float64),
        b64_real_future=starts_64.real_future.astype(np.float32),
        b64_gen_path0=roll_knn.paths[:, 0].astype(np.float32),
        b64_gen_cum_dm=knn_cum_dm,
        b64_init_raw_ctx=starts_64.init_raw_ctx.astype(np.float32),
        fc_real_future=fc_starts.real_future.astype(np.float32),
        fc_var_paths_dm=roll_var.paths[:, :, :, TARGET_DM].astype(np.float32),
        fc_pers_paths_dm=roll_pers.paths[:, :, :, TARGET_DM].astype(np.float32),
    )
    print(f"[cache] wrote {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")
    return out_path


def build_daily_timeline_cache(
    run_dir: Path,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    n_starts_per_day: int = 500,
    n_paths: int = 20,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Evaluate 64 s price KS, 60 s Cov80, and daily mean VSTOXX across all 121 trading days."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"timeline_121d_{run_dir.name}.json"
    if out_path.is_file() and not force:
        print(f"[cache] reusing {out_path.name}")
        return out_path

    t0 = time.perf_counter()
    ema, tf, meta, dev = load_ema_checkpoint(run_dir, device=device)
    split = meta["split"]
    res = meta["res"]
    dt = cfg.step_s(res)
    w = cfg.block_steps(res)
    step_fn = make_gan_step_sampler(ema, tf, dev)

    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    day_to_split: dict[date, str] = {}
    for split_name in ("train", "val", "test", "stress"):
        for d in sp.get(split_name, []):
            day_to_split[d] = split_name

    k60 = int(round(60.0 / dt))
    rows: list[dict[str, Any]] = []
    print(f"[cache] computing 121-day timeline for {run_dir.name} ({n_starts_per_day} starts x {n_paths} paths/day)...")
    for di, day in enumerate(days):
        arr = load_day_arrays(day, res, tf)
        starts = sample_rollout_starts([arr], n_starts=n_starts_per_day, horizon_steps=w, res=res, seed=seed + di)
        roll = run_rollouts(starts, step_fn, tf, res=res, n_paths=n_paths, seed=seed + 1000 + di)
        b64 = evaluate_64s_blocks(starts.real_future, roll.paths)
        r_cum = np.cumsum(starts.real_future[:, :, TARGET_DM], axis=1)[:, k60 - 1]
        g_cum = np.cumsum(roll.paths[:, :, :, TARGET_DM], axis=2)[:, :, k60 - 1]
        cov80 = interval_coverage(r_cum, g_cum, level=0.80)
        crps60 = crps_empirical(r_cum, g_cum)
        vx_valid = arr.raw_ctx[:, _CTX_VX_VALID] > 0.5
        vx_mean = float(arr.raw_ctx[vx_valid, _CTX_VX_LEVEL].mean()) if vx_valid.any() else float("nan")
        rows.append(
            {
                "day": day.isoformat(),
                "split": day_to_split.get(day, "other"),
                "price_ks": float(b64["realism_table"]["price_realism"]["ks"]),
                "vol_ks": float(b64["realism_table"]["volume_realism"]["ks"]),
                "cov80_60s": float(cov80),
                "crps_60s": float(crps60),
                "vstoxx_mean": vx_mean if np.isfinite(vx_mean) else None,
            }
        )

    payload = {"run": run_dir.name, "split": split, "res": res, "days": rows}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[cache] wrote {out_path.name} ({len(rows)} days) in {time.perf_counter() - t0:.1f}s")
    return out_path


# ---------------------------------------------------------------------------
# Group A: Generated vs Real (`figures/a_gen-vs-real/`)
# ---------------------------------------------------------------------------


def _load_caches_for_period(
    run_dirs: list[Path],
    period: str,
    cache_dir: Path,
    *,
    device: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load (building if absent) all GAN seed caches and the matched k-NN cache for `period`."""
    gan_caches: list[dict[str, Any]] = []
    for rd in run_dirs:
        p = build_model_cache(rd, period, cache_dir=cache_dir, device=device)
        gan_caches.append(dict(np.load(p, allow_pickle=False)))
    tf = GANTransform.load(run_dirs[0] / "transform.json")
    knn_path = build_knn_cache(tf, period, cache_dir=cache_dir)
    knn_cache = dict(np.load(knn_path, allow_pickle=False))
    return gan_caches, knn_cache


def plot_group_a(
    run_dirs: list[Path],
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    json_dir: Path = DEFAULT_JSON_DIR,
    device: str = "auto",
    split: str = DEFAULT_SPLIT,
    res: str = DEFAULT_RES,
) -> list[tuple[Path, str]]:
    """Generate Group A (generated vs real) figures for June test and April stress."""
    out_dir = fig_root / "a_gen-vs-real"
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = cfg.step_s(res)
    w = cfg.block_steps(res)

    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    real_ref = {
        period: compute_real_reference_facts(
            sp[period], res=res, cache_path=cache_dir / f"real_ref_split{split}_{res}_{period}.json"
        )
        for period in ("test", "stress")
    }
    evals = find_main_eval_jsons(json_dir, config_name=MAIN_CONFIG_2S, split=split, res=res)
    caches: dict[str, list[dict[str, Any]]] = {}
    knn_caches: dict[str, dict[str, Any]] = {}
    for period in ("test", "stress"):
        caches[period], knn_caches[period] = _load_caches_for_period(run_dirs, period, cache_dir, device=device)

    entries: list[tuple[Path, str]] = []

    # A1. Fan chart of paths: 3 representative starts (calm June, busy June, April crisis) x (64 s, 1 h)
    c_test0 = caches["test"][0]
    c_stress0 = caches["stress"][0]
    meta_t = json.loads(str(c_test0["fan_meta_json"]))
    meta_s = json.loads(str(c_stress0["fan_meta_json"]))
    fan_items = [
        (meta_t[0], c_test0["fan_init_mid"][0], c_test0["fan_real_mids_1h"][0], c_test0["fan_gen_mids_1h"][0]),
        (meta_t[1], c_test0["fan_init_mid"][1], c_test0["fan_real_mids_1h"][1], c_test0["fan_gen_mids_1h"][1]),
        (meta_s[0], c_stress0["fan_init_mid"][0], c_stress0["fan_real_mids_1h"][0], c_stress0["fan_gen_mids_1h"][0]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.2))
    for col, (fm, m0, r_mids, g_mids) in enumerate(fan_items):
        r_rel = r_mids - m0
        g_rel = g_mids - m0
        for row, (h_steps, x_scale, xlab, h_lbl) in enumerate(
            ((w, dt, "Time (s)", "64 s"), (len(r_rel), dt / 60.0, "Time (min)", "1 h"))
        ):
            ax = axes[row, col]
            _style_axis(ax)
            xs = np.arange(1, h_steps + 1) * x_scale
            g_sub = g_rel[:, :h_steps]
            for pi in range(min(20, g_sub.shape[0])):
                ax.plot(xs, g_sub[pi], color=GAN_COLOR, alpha=0.08, linewidth=0.6)
            p05, p50, p95 = np.quantile(g_sub, [0.05, 0.50, 0.95], axis=0)
            ax.fill_between(xs, p05, p95, color=GAN_COLOR, alpha=0.22, label="GAN 5-95%")
            ax.plot(xs, p50, color=GAN_COLOR, linewidth=1.6, label="GAN median")
            ax.plot(xs, r_rel[:h_steps], color=REAL_COLOR, linewidth=1.6, label="Real path")
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            if row == 0:
                ax.set_title(
                    f"{fm['title']}\n{fm['day']} {fm['utc']} UTC (rv300={fm['rv_300']:.1f}, VX={fm['vstoxx']:.1f})",
                    fontsize=9.5,
                )
            ax.set_xlabel(xlab, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{h_lbl} mid move (ticks)", fontsize=9)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group A: Fan Chart of 100 Simulated Mid-Price Paths (Seed 42)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a01_fan_chart_paths")
    entries.append((p, "Group A: Fan chart of 100 simulated paths (64 s & 1 h) from calm June, busy June, and April crisis starts"))

    # A2. Order-book heatmap (real minute vs simulated minute, June & April)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True, sharey=True)
    y_labels = [f"B{k}" for k in range(L, 0, -1)] + [f"A{k}" for k in range(1, L + 1)]
    t_axis = np.arange(1, w + 1) * dt
    im_ref = None
    for row, period in enumerate(("test", "stress")):
        c0 = caches[period][0]
        # Pick the median-volatility start so the displayed minute is representative
        rv_per_start = np.sqrt(np.sum(c0["b64_real_future"][:, :, TARGET_DM] ** 2, axis=1))
        idx = int(np.argsort(rv_per_start)[len(rv_per_start) // 2])
        r_blk = c0["b64_real_future"][idx]
        g_blk = c0["b64_gen_path0"][idx]
        r_mat = np.concatenate([r_blk[:, TARGET_BID_VOL][:, ::-1], r_blk[:, TARGET_ASK_VOL]], axis=1).T
        g_mat = np.concatenate([g_blk[:, TARGET_BID_VOL][:, ::-1], g_blk[:, TARGET_ASK_VOL]], axis=1).T
        vmax = float(np.quantile(np.concatenate([r_mat.ravel(), g_mat.ravel()]), 0.98))
        for col, (mat, kind) in enumerate(((r_mat, "Real"), (g_mat, "GAN (seed 42)"))):
            ax = axes[row, col]
            im_ref = ax.imshow(
                mat,
                aspect="auto",
                origin="lower",
                cmap="viridis",
                vmin=0.0,
                vmax=max(vmax, 1.0),
                extent=[t_axis[0], t_axis[-1], -0.5, 2 * L - 0.5],
            )
            ax.axhline(L - 0.5, color="white", linestyle="--", linewidth=1.1)
            ax.set_yticks([0, 4, 9, 10, 14, 19])
            ax.set_yticklabels([y_labels[i] for i in (0, 4, 9, 10, 14, 19)], fontsize=8)
            ax.set_title(f"{_period_label(period)} — {kind} (64 s book)", fontsize=10)
            if row == 1:
                ax.set_xlabel("Time inside block (s)", fontsize=9)
            if col == 0:
                ax.set_ylabel("Book level (Bid bottom / Ask top)", fontsize=9)
    fig.subplots_adjust(right=0.90, hspace=0.28, wspace=0.12)
    cax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    if im_ref is not None:
        fig.colorbar(im_ref, cax=cax, label="Resting volume (lots)")
    fig.suptitle("Group A: Order-Book Volume Heatmap (One Real vs One Simulated Minute)", fontsize=12, y=0.98)
    p, _ = _save_fig(fig, out_dir / "a02_order_book_heatmap")
    entries.append((p, "Group A: Order-book levels x time volume heatmap (real vs GAN minute, June & April)"))

    # A3. Next-step histograms (dm, spread, n_trd) from 20k one-step cache
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.2))
    for row, period in enumerate(("test", "stress")):
        r_os = caches[period][0]["os_real_next"]
        g_os_list = [c["os_gen_next"] for c in caches[period]]
        g_os_all = np.concatenate(g_os_list, axis=0)

        # Panel 0: dm on tick grid [-3..+3]
        ax = axes[row, 0]
        _style_axis(ax)
        dm_r = r_os[:, TARGET_DM]
        dm_g = g_os_all[:, TARGET_DM]
        grid_dm = np.arange(-3.0, 3.01, 0.5)
        w_bar = 0.19
        r_freq = [float(np.mean(np.isclose(dm_r, v))) for v in grid_dm]
        g_freq = [float(np.mean(np.isclose(dm_g, v))) for v in grid_dm]
        ax.bar(grid_dm - w_bar / 2, r_freq, width=w_bar, color=REAL_COLOR, alpha=0.85, label="Real")
        ax.bar(grid_dm + w_bar / 2, g_freq, width=w_bar, color=GAN_COLOR, alpha=0.85, label="GAN (3 seeds)")
        ax.set_title(f"{_period_label(period)}: dm (KS={ks_distance(dm_r, dm_g):.4f})", fontsize=9.5)
        ax.set_xlabel("Mid change dm (ticks)", fontsize=9)
        ax.set_ylabel("Share", fontsize=9)
        if row == 0:
            ax.legend(frameon=False, fontsize=8)

        # Panel 1: spread on integer ticks 1..5+
        ax = axes[row, 1]
        _style_axis(ax)
        sp_r = np.minimum(np.rint(r_os[:, TARGET_SPREAD]), 5)
        sp_g = np.minimum(np.rint(g_os_all[:, TARGET_SPREAD]), 5)
        xs = np.arange(1, 6)
        ax.bar(xs - 0.18, [float(np.mean(sp_r == k)) for k in xs], width=0.35, color=REAL_COLOR, alpha=0.85, label="Real")
        ax.bar(xs + 0.18, [float(np.mean(sp_g == k)) for k in xs], width=0.35, color=GAN_COLOR, alpha=0.85, label="GAN")
        ax.set_xticks(xs)
        ax.set_xticklabels(["1", "2", "3", "4", "5+"])
        ax.set_title(
            f"{_period_label(period)}: spread (KS={ks_distance(r_os[:, TARGET_SPREAD], g_os_all[:, TARGET_SPREAD]):.4f})",
            fontsize=9.5,
        )
        ax.set_xlabel("Spread (ticks)", fontsize=9)

        # Panel 2: trade count histogram
        ax = axes[row, 2]
        _style_axis(ax)
        nt_r = np.rint(np.expm1(np.maximum(r_os[:, _FLOW_N_TRD], 0.0)))
        nt_g = np.rint(np.expm1(np.maximum(g_os_all[:, _FLOW_N_TRD], 0.0)))
        hi = max(10, int(np.quantile(nt_r, 0.99)))
        bins = np.arange(-0.5, hi + 1.5, 1.0)
        ax.hist(np.clip(nt_r, 0, hi), bins=bins, density=True, histtype="step", color=REAL_COLOR, linewidth=1.8, label="Real")
        ax.hist(np.clip(nt_g, 0, hi), bins=bins, density=True, color=GAN_COLOR, alpha=0.45, label="GAN (3 seeds)")
        ax.set_title(f"{_period_label(period)}: n_trd (KS={ks_distance(nt_r, nt_g):.4f})", fontsize=9.5)
        ax.set_xlabel("Trades per 2 s step", fontsize=9)

    fig.suptitle("Group A: One-Step Marginal Histograms (20,000 Pairs, Main 2 s GAN)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a03_next_step_histograms")
    entries.append((p, "Group A: Next-step histograms of dm, spread, and trade count with KS distances (June & April)"))

    # A4. 64 s return distribution + QQ plot (0.1-99.9% quantiles)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    qq_probs = np.linspace(0.001, 0.999, 250)
    for row, period in enumerate(("test", "stress")):
        r_ret = caches[period][0]["b64_real_future"][:, :, TARGET_DM].sum(axis=1)
        g_ret = np.concatenate([c["b64_gen_cum_dm"][:, :, -1].ravel() for c in caches[period]])
        k_ret = knn_caches[period]["b64_gen_cum_dm"][:, :, -1].ravel()

        ax_h, ax_q = axes[row, 0], axes[row, 1]
        _style_axis(ax_h)
        _style_axis(ax_q)
        lim = float(np.quantile(np.abs(r_ret), 0.995))
        bins = np.linspace(-lim, lim, 49)
        ax_h.hist(r_ret, bins=bins, density=True, histtype="step", color=REAL_COLOR, linewidth=1.9, label="Real")
        ax_h.hist(g_ret, bins=bins, density=True, color=GAN_COLOR, alpha=0.38, label=f"GAN (KS={ks_distance(r_ret, g_ret):.3f})")
        ax_h.hist(k_ret, bins=bins, density=True, histtype="step", color=KNN_COLOR, linestyle="--", linewidth=1.4, label=f"k-NN (KS={ks_distance(r_ret, k_ret):.3f})")
        ax_h.set_title(f"{_period_label(period)}: 64 s Return Distribution", fontsize=10)
        ax_h.set_xlabel("64 s cumulative mid change (ticks)", fontsize=9)
        ax_h.set_ylabel("Density", fontsize=9)
        ax_h.legend(frameon=False, fontsize=8)

        qr = np.quantile(r_ret, qq_probs)
        qg = np.quantile(g_ret, qq_probs)
        qk = np.quantile(k_ret, qq_probs)
        lo_q, hi_q = float(min(qr.min(), qg.min())), float(max(qr.max(), qg.max()))
        ax_q.plot([lo_q, hi_q], [lo_q, hi_q], color=REAL_COLOR, linestyle="--", linewidth=1.0, label="45 deg")
        ax_q.plot(qr, qg, color=GAN_COLOR, linewidth=1.8, label="GAN vs Real")
        ax_q.plot(qr, qk, color=KNN_COLOR, linewidth=1.4, linestyle=":", label="k-NN vs Real")
        ax_q.set_title(f"{_period_label(period)}: 64 s Return QQ (0.1%-99.9%)", fontsize=10)
        ax_q.set_xlabel("Real quantile (ticks)", fontsize=9)
        ax_q.set_ylabel("Simulated quantile (ticks)", fontsize=9)
        ax_q.legend(frameon=False, fontsize=8)

    fig.suptitle("Group A: 64 s Return Distribution and Tail QQ Plot (June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a04_return_64s_distribution")
    entries.append((p, "Group A: 64 s return histogram and 0.1-99.9% tail QQ plot, Real vs GAN vs k-NN (June & April)"))

    # A5. Level-volume histograms (2 x 10 small panels) for June and April
    for period, tag in (("test", "june"), ("stress", "april")):
        r_blk = caches[period][0]["b64_real_future"]
        g_blk = np.concatenate([c["b64_gen_path0"] for c in caches[period]], axis=0)
        fig, axes = plt.subplots(2, L, figsize=(18.5, 4.6), sharey=False)
        for side_i, (slc, s_lbl) in enumerate(((TARGET_ASK_VOL, "Ask"), (TARGET_BID_VOL, "Bid"))):
            for lvl in range(L):
                ax = axes[side_i, lvl]
                _style_axis(ax)
                rv = r_blk[:, :, slc.start + lvl].ravel()
                gv = g_blk[:, :, slc.start + lvl].ravel()
                hi = float(np.quantile(rv, 0.98))
                bins = np.linspace(0.0, max(hi, 10.0), 25)
                ax.hist(np.clip(rv, 0, hi), bins=bins, density=True, histtype="step", color=REAL_COLOR, linewidth=1.2)
                ax.hist(np.clip(gv, 0, hi), bins=bins, density=True, color=GAN_COLOR, alpha=0.45)
                ax.set_title(f"{s_lbl} L{lvl + 1}", fontsize=8)
                ax.tick_params(labelsize=6.5)
                if lvl == 0:
                    ax.set_ylabel("Density", fontsize=8)
                if side_i == 1:
                    ax.set_xlabel("Lots", fontsize=7)
        fig.suptitle(f"Group A: Level-Volume Distributions across 20 Book Levels ({_period_label(period)})", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        p, _ = _save_fig(fig, out_dir / f"a05_level_volume_histograms_{tag}")
        entries.append((p, f"Group A: 2x10 level-volume histograms (Ask/Bid L1-L10), Real vs GAN ({_period_label(period)})"))

    # A6. Volume-change 20x20 correlation heatmaps (Real, Simulated, Difference)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    ticks_20 = [0, 4, 9, 10, 14, 19]
    tick_lbls = ["A1", "A5", "A10", "B1", "B5", "B10"]
    for row, period in enumerate(("test", "stress")):
        r_blk = caches[period][0]["b64_real_future"]
        g_blk = np.concatenate([c["b64_gen_path0"] for c in caches[period]], axis=0)
        r_dv = np.diff(r_blk[:, :, TARGET_VOL], axis=1)
        g_dv = np.diff(g_blk[:, :, TARGET_VOL], axis=1)
        c_real = volume_change_corr_matrix(r_dv)
        c_gen = volume_change_corr_matrix(g_dv)
        c_diff = c_gen - c_real
        off = ~np.eye(2 * L, dtype=bool)
        mae = float(np.mean(np.abs(c_diff[off])))

        for col, (mat, title) in enumerate(
            (
                (c_real, f"{_period_label(period)} — Real"),
                (c_gen, f"{_period_label(period)} — GAN (3 seeds)"),
                (c_diff, f"{_period_label(period)} — Diff (MAE={mae:.3f})"),
            )
        ):
            ax = axes[row, col]
            im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r", origin="upper")
            ax.axhline(L - 0.5, color="black", linewidth=0.8)
            ax.axvline(L - 0.5, color="black", linewidth=0.8)
            ax.set_xticks(ticks_20)
            ax.set_xticklabels(tick_lbls, fontsize=8)
            ax.set_yticks(ticks_20)
            ax.set_yticklabels(tick_lbls, fontsize=8)
            ax.set_title(title, fontsize=10)
    fig.subplots_adjust(right=0.91, hspace=0.28, wspace=0.18)
    cax = fig.add_axes([0.93, 0.14, 0.016, 0.72])
    fig.colorbar(im, cax=cax, label="Correlation / Difference")
    fig.suptitle("Group A: 20x20 Volume-Change Correlation Heatmaps (Real, GAN, Difference)", fontsize=12, y=0.98)
    p, _ = _save_fig(fig, out_dir / "a06_volume_change_corr_heatmaps")
    entries.append((p, "Group A: 20x20 volume-change correlation heatmaps (Real, GAN, Difference; June & April)"))

    # A7. |r| autocorrelation (2 s to 10 min, log x-axis) — uses canonical real_ref identical to Group D
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        r_lags = np.asarray(real_ref[period]["abs_return_acf"]["lags_s"], dtype=np.float64)
        r_vals = np.asarray(real_ref[period]["abs_return_acf"]["values"], dtype=np.float64)
        ax.plot(r_lags, r_vals, color=REAL_COLOR, marker="o", linewidth=2.0, markersize=4.5, label="Real")

        gen_curves = []
        for si, ev in enumerate(evals):
            acf_d = ev.get(period, {}).get("stylized_facts", {}).get("abs_return_acf_10m", {})
            if acf_d.get("lags_s"):
                lx = np.asarray(acf_d["lags_s"], dtype=np.float64)
                gy = np.asarray(acf_d["gen"], dtype=np.float64)
                ax.plot(lx, gy, color=SEED_COLORS[si % len(SEED_COLORS)], alpha=0.45, linewidth=1.1, label=f"GAN s{ev['meta']['seed']}")
                if len(lx) == len(r_lags):
                    gen_curves.append(gy)
        if gen_curves:
            g_mean = np.mean(gen_curves, axis=0)
            ax.plot(r_lags, g_mean, color=GAN_COLOR, marker="s", linewidth=2.0, markersize=4.0, label="GAN mean")
        ax.set_xscale("log")
        ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        ax.set_title(f"{_period_label(period)}: |r| Autocorrelation", fontsize=10)
        ax.set_xlabel("Lag (seconds, log scale)", fontsize=9)
        if col == 0:
            ax.set_ylabel("Autocorrelation of |dm|", fontsize=9)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Group A: Volatility Clustering (|r| Autocorrelation, 2 s to 10 min)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "a07_abs_return_acf")
    entries.append((p, "Group A: |r| autocorrelation from 2 s to 10 min, Real vs GAN (3 seeds, June & April)"))

    # A8. Signature plot (RV/s vs sampling interval + gen/real ratio) — identical real_ref to Group D
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), sharex="col", gridspec_kw={"height_ratios": [2.2, 1.0]})
    for col, period in enumerate(("test", "stress")):
        ax_top, ax_bot = axes[0, col], axes[1, col]
        _style_axis(ax_top)
        _style_axis(ax_bot)
        sig_r = real_ref[period]["signature_plot"]
        xs = np.array([float(hs) for hs in SIGNATURE_INTERVALS_S])
        r_y = np.array([sig_r[f"{hs}s"]["rv_per_s"] for hs in SIGNATURE_INTERVALS_S])
        r_lo = np.array([sig_r[f"{hs}s"]["day_min"] for hs in SIGNATURE_INTERVALS_S])
        r_hi = np.array([sig_r[f"{hs}s"]["day_max"] for hs in SIGNATURE_INTERVALS_S])
        ax_top.fill_between(xs, r_lo, r_hi, color=RANGE_COLOR, alpha=0.30, label="Real day range")
        ax_top.plot(xs, r_y, color=REAL_COLOR, marker="o", linewidth=2.0, markersize=4.5, label="Real")

        gen_mat = []
        for si, ev in enumerate(evals):
            sp_d = ev.get(period, {}).get("stylized_facts", {}).get("signature_plot", {})
            if all(f"{hs}s" in sp_d for hs in SIGNATURE_INTERVALS_S):
                gy = np.array([sp_d[f"{hs}s"]["gen_rv_per_s"] for hs in SIGNATURE_INTERVALS_S])
                gen_mat.append(gy)
                ax_top.plot(xs, gy, color=SEED_COLORS[si % len(SEED_COLORS)], alpha=0.45, linewidth=1.1, label=f"GAN s{ev['meta']['seed']}")
                ax_bot.plot(xs, gy / np.maximum(r_y, 1e-12), color=SEED_COLORS[si % len(SEED_COLORS)], alpha=0.45, linewidth=1.1)
        if gen_mat:
            gm = np.mean(gen_mat, axis=0)
            ax_top.plot(xs, gm, color=GAN_COLOR, marker="s", linewidth=2.0, markersize=4.0, label="GAN mean")
            ax_bot.plot(xs, gm / np.maximum(r_y, 1e-12), color=GAN_COLOR, marker="s", linewidth=2.0, markersize=4.0)
        ax_bot.axhspan(0.80, 1.25, color=TARGET_BAND_COLOR, alpha=0.65, label="0.8-1.25 band")
        ax_bot.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=0.9)
        ax_top.set_xscale("log")
        ax_bot.set_xscale("log")
        ax_top.set_title(f"{_period_label(period)}: Signature Plot", fontsize=10)
        ax_bot.set_xlabel("Sampling interval (s, log scale)", fontsize=9)
        if col == 0:
            ax_top.set_ylabel("Realised variance / s (ticks^2/s)", fontsize=9)
            ax_bot.set_ylabel("Gen / Real", fontsize=9)
            ax_top.legend(frameon=False, fontsize=7.8, loc="best")
    fig.suptitle("Group A: Volatility Signature Plot and Gen/Real Ratio (June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a08_signature_plot")
    entries.append((p, "Group A: Volatility signature plot (RV/s vs interval) with Gen/Real ratio sub-panel (June & April)"))

    # A9. Depth profile (mirrored bars: bid left, ask right) — identical real_ref to Group D
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
    lvls = np.arange(1, L + 1)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        dp_r = real_ref[period]["depth_profile"]
        bid_r = np.asarray(dp_r["bid_mean"], dtype=np.float64)
        ask_r = np.asarray(dp_r["ask_mean"], dtype=np.float64)
        bid_g_list, ask_g_list = [], []
        for ev in evals:
            dp_g = ev.get(period, {}).get("stylized_facts", {}).get("depth_profile", {})
            if dp_g:
                bid_g_list.append(np.asarray(dp_g["bid_gen"], dtype=np.float64))
                ask_g_list.append(np.asarray(dp_g["ask_gen"], dtype=np.float64))
        ax.barh(lvls - 0.18, -bid_r, height=0.35, color=REAL_COLOR, alpha=0.85, label="Real")
        ax.barh(lvls - 0.18, ask_r, height=0.35, color=REAL_COLOR, alpha=0.85)
        if bid_g_list:
            bm = np.mean(bid_g_list, axis=0)
            am = np.mean(ask_g_list, axis=0)
            ax.barh(lvls + 0.18, -bm, height=0.35, color=GAN_COLOR, alpha=0.82, label="GAN (3-seed mean)")
            ax.barh(lvls + 0.18, am, height=0.35, color=GAN_COLOR, alpha=0.82)
        ax.axvline(0.0, color=REAL_COLOR, linewidth=1.0)
        ax.set_yticks(lvls)
        ax.set_yticklabels([f"L{k}" for k in lvls])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
        ax.set_xlabel("Mean resting volume (lots)   [Bid left | Ask right]", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Average Depth Profile", fontsize=10)
        if col == 0:
            ax.set_ylabel("Book level", fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Group A: Mirrored Order-Book Depth Profile (Levels 1-10, June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "a09_depth_profile")
    entries.append((p, "Group A: Mirrored depth profile (bid left, ask right, levels 1-10), Real vs GAN (June & April)"))

    # A10. Intraday seasonality (4 UTC buckets + finer 30-min curve from 1 h cache) — identical real_ref to Group D
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
    for row, period in enumerate(("test", "stress")):
        s30_r = real_ref[period]["intraday_30m"]
        c_hrs = np.asarray(s30_r["centers_h"], dtype=np.float64)

        # Compute 30-min GAN profile from 1 h caches (pooled over 3 seeds)
        gan_dm2 = [[] for _ in range(len(UTC_30M_EDGES) - 1)]
        gan_sp = [[] for _ in range(len(UTC_30M_EDGES) - 1)]
        gan_dep = [[] for _ in range(len(UTC_30M_EDGES) - 1)]
        step_ns = int(round(dt * NS))
        for c in caches[period]:
            h_len = c["h1_gen_dm"].shape[1]
            t_grid = c["h1_start_t_ns"][:, None] + (np.arange(1, h_len + 1, dtype=np.int64) * step_ns)[None, :]
            hrs_g = ((t_grid // NS) % 86_400) / 3600.0
            dm_g = c["h1_gen_dm"]
            sp_g = c["h1_gen_spread"]
            dep_g = c["h1_gen_depth"]
            for bi in range(len(UTC_30M_EDGES) - 1):
                lo_h, hi_h = UTC_30M_EDGES[bi], UTC_30M_EDGES[bi + 1]
                m = (hrs_g >= lo_h) & (hrs_g < hi_h + (0.01 if bi == len(UTC_30M_EDGES) - 2 else 0.0))
                if m.any():
                    gan_dm2[bi].append(dm_g[m] ** 2)
                    gan_sp[bi].append(sp_g[m])
                    gan_dep[bi].append(dep_g[m])

        g30_vol = [float(np.sqrt(np.mean(np.concatenate(v)))) if v else np.nan for v in gan_dm2]
        g30_sp = [float(np.mean(np.concatenate(v))) if v else np.nan for v in gan_sp]
        g30_dep = [float(np.mean(np.concatenate(v))) if v else np.nan for v in gan_dep]
        g30_hrs = np.array([0.5 * (UTC_30M_EDGES[i] + UTC_30M_EDGES[i + 1]) for i in range(len(UTC_30M_EDGES) - 1)])

        # Also extract 4-bucket means from JSON for coarse step overlay
        s4_r = real_ref[period]["intraday_4"]
        b_centers = [0.5 * (lo + hi) for _, lo, hi in SEASONALITY_BUCKETS]
        for col, (metric_key, g30_y, ylab, title_m) in enumerate(
            (
                ("vol_rms", g30_vol, "Step RMS |dm| (ticks)", "Volatility"),
                ("spread_mean", g30_sp, "Mean spread (ticks)", "Spread"),
                ("depth_mean", g30_dep, "Mean total depth (lots)", "Total Depth"),
            )
        ):
            ax = axes[row, col]
            _style_axis(ax)
            ax.plot(c_hrs, s30_r[metric_key], color=REAL_COLOR, marker="o", linewidth=1.8, markersize=3.8, label="Real (30-min)")
            ax.plot(g30_hrs, g30_y, color=GAN_COLOR, marker="s", linewidth=1.8, markersize=3.8, label="GAN 1h cache (30-min)")
            # 4-bucket JSON markers
            r4_vals = [s4_r[lbl][metric_key] for lbl, _, _ in SEASONALITY_BUCKETS if lbl in s4_r]
            if len(r4_vals) == len(b_centers):
                ax.scatter(b_centers, r4_vals, color=REAL_COLOR, marker="D", s=34, zorder=5, label="Real (4-bucket)" if row == 0 and col == 0 else None)
            ax.set_title(f"{_period_label(period)}: {title_m}", fontsize=10)
            ax.set_xticks([8, 10, 12, 14])
            ax.set_xticklabels(["08:00", "10:00", "12:00", "14:00"])
            if row == 1:
                ax.set_xlabel("Time of day (UTC)", fontsize=9)
            ax.set_ylabel(ylab, fontsize=8.5)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=7.8)
    fig.suptitle("Group A: Intraday Seasonality (30-min Profile + 4 UTC Buckets, June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a10_intraday_seasonality")
    entries.append((p, "Group A: Intraday seasonality of volatility, spread, and depth (30-min + 4-bucket, June & April)"))

    # A11. VSTOXX relationship (64 s RV vs vx_level per start, real vs generated + Spearman)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        vx_r = real_ref[period]["vstoxx"]
        # Canonical real binned curve + scatter
        ax.scatter(vx_r["sample_vx"], vx_r["sample_rv64"], color=REAL_COLOR, alpha=0.10, s=8, rasterized=True)
        ax.plot(vx_r["bin_vx"], vx_r["bin_rv64"], color=REAL_COLOR, marker="o", linewidth=2.0, label=f"Real (rho={vx_r['spearman_vx_rv']:+.3f})")

        # Generated binned curve from 64 s cache (mean over 64 paths per start, pooled over 3 seeds)
        vx_g_all, rv_g_all = [], []
        for c in caches[period]:
            ctx = c["b64_init_raw_ctx"]
            ok = ctx[:, _CTX_VX_VALID] > 0.5
            vx_g_all.append(ctx[ok, _CTX_VX_LEVEL])
            # Reconstruct step dm from cumulative dm for 64 paths
            cum = c["b64_gen_cum_dm"][ok]  # (N_ok, 64, W)
            dm_p = np.diff(np.concatenate([np.zeros((cum.shape[0], cum.shape[1], 1), dtype=cum.dtype), cum], axis=2), axis=2)
            rv_p = np.sqrt(np.sum(dm_p * dm_p, axis=2)).mean(axis=1)
            rv_g_all.append(rv_p)
        vx_g = np.concatenate(vx_g_all)
        rv_g = np.concatenate(rv_g_all)
        rho_g = _safe_spearman(vx_g, rv_g)
        qs = np.unique(np.quantile(vx_g, np.linspace(0.0, 1.0, 11)))
        bx, by = [], []
        for qi in range(len(qs) - 1):
            hi_cmp = vx_g <= qs[qi + 1] if qi == len(qs) - 2 else vx_g < qs[qi + 1]
            m = (vx_g >= qs[qi]) & hi_cmp
            if m.sum() >= 5:
                bx.append(float(vx_g[m].mean()))
                by.append(float(rv_g[m].mean()))
        ax.plot(bx, by, color=GAN_COLOR, marker="s", linewidth=2.0, label=f"GAN 3-seed (rho={rho_g:+.3f})")

        json_rhos = [
            ev[period]["vstoxx_relationship"]["spearman_vx_rv_gen"]
            for ev in evals
            if period in ev and ev[period] and "spearman_vx_rv_gen" in ev[period].get("vstoxx_relationship", {})
        ]
        if json_rhos:
            ax.text(
                0.03,
                0.95,
                f"Eval JSON Spearman(VX, RV): {np.mean(json_rhos):+.3f} (range {min(json_rhos):+.3f}..{max(json_rhos):+.3f})",
                transform=ax.transAxes,
                fontsize=8,
                va="top",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
            )
        ax.set_title(f"{_period_label(period)}: 64 s Realised Volatility vs VSTOXX", fontsize=10)
        ax.set_xlabel("VSTOXX level (vol points)", fontsize=9)
        ax.set_ylabel("64 s realised volatility (ticks)", fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Group A: Cross-Market VSTOXX Relationship (Real vs Main 2 s GAN)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "a11_vstoxx_relationship")
    entries.append((p, "Group A: 64 s realised volatility against VSTOXX level with Spearman correlations (June & April)"))

    # A12. Spread-state shares (1, 2, 3+ ticks; one-step and 64 s; stacked bars) — identical real_ref to Group D
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        r_sh = real_ref[period]["spread_shares"]
        gan_os = spread_shares(np.concatenate([c["os_gen_next"][:, TARGET_SPREAD] for c in caches[period]]))
        gan_64 = spread_shares(np.concatenate([c["b64_gen_path0"][:, :, TARGET_SPREAD].ravel() for c in caches[period]]))
        knn_64 = spread_shares(knn_caches[period]["b64_gen_path0"][:, :, TARGET_SPREAD].ravel())
        cats = ["Real\n(grid)", "GAN\n(1-step)", "GAN\n(64 s)", "k-NN\n(64 s)"]
        dicts = [r_sh, gan_os, gan_64, knn_64]
        s1 = np.array([d["spread_1"] for d in dicts])
        s2 = np.array([d["spread_2"] for d in dicts])
        s3 = np.array([d["spread_3plus"] for d in dicts])
        xs = np.arange(len(cats))
        ax.bar(xs, s1, color="#2b6cb0", label="1 tick")
        ax.bar(xs, s2, bottom=s1, color="#ed8936", label="2 ticks")
        ax.bar(xs, s3, bottom=s1 + s2, color="#c53030", label="3+ ticks")
        for xi, v1 in enumerate(s1):
            ax.text(xi, v1 / 2, f"{100 * v1:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(cats, fontsize=9)
        ax.set_ylim(0.0, 1.04)
        ax.set_title(f"{_period_label(period)}: Spread-State Shares", fontsize=10)
        if col == 0:
            ax.set_ylabel("Share of steps", fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Group A: Spread-State Shares (1, 2, and 3+ Ticks, June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "a12_spread_state_shares")
    entries.append((p, "Group A: Spread-state shares (1, 2, 3+ ticks) for Real, GAN 1-step/64 s, and k-NN (June & April)"))

    # A13. Order-flow plots (imbalance ACF, OFI-return corr, binned OFI -> next dm) — identical real_ref to Group D
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
    for row, period in enumerate(("test", "stress")):
        # Panel 0: Imbalance ACF
        ax0 = axes[row, 0]
        _style_axis(ax0)
        r_imb = real_ref[period]["imbalance_acf"]
        lags = np.asarray(r_imb["lags"])
        ax0.plot(lags, r_imb["values"], color=REAL_COLOR, marker="o", linewidth=2.0, label="Real")
        g_imbs = [
            ev[period]["blocks_64s"]["microstructure_path_shape"]["imbalance_acf"]["gen"]
            for ev in evals
            if period in ev and ev[period]
        ]
        if g_imbs:
            ax0.plot(lags, np.mean(g_imbs, axis=0), color=GAN_COLOR, marker="s", linewidth=2.0, label="GAN (3-seed mean)")
        ax0.set_title(f"{_period_label(period)}: Book Imbalance ACF", fontsize=9.5)
        ax0.set_xlabel("Lag (steps)", fontsize=9)
        ax0.set_ylabel("Autocorrelation", fontsize=9)
        if row == 0:
            ax0.legend(frameon=False, fontsize=8)

        # Panel 1: OFI-return correlation bars
        ax1 = axes[row, 1]
        _style_axis(ax1)
        r_oc = real_ref[period]["ofi_return_corr"]
        keys = ("ofi1_dm_lag0", "ofi10_dm_lag0", "ofi1_dm_lead1")
        lbls = ("OFI1 vs dm\n(lag 0)", "OFI10 vs dm\n(lag 0)", "OFI1 vs dm\n(lead 1)")
        r_vals = [r_oc[k] for k in keys]
        g_vals = []
        for k in keys:
            vals_k = [
                ev[period]["blocks_64s"]["microstructure_path_shape"]["ofi_return_corr"][f"{k}_gen"]
                for ev in evals
                if period in ev and ev[period]
            ]
            g_vals.append(float(np.mean(vals_k)) if vals_k else 0.0)
        xs = np.arange(len(keys))
        ax1.bar(xs - 0.18, r_vals, width=0.35, color=REAL_COLOR, label="Real")
        ax1.bar(xs + 0.18, g_vals, width=0.35, color=GAN_COLOR, label="GAN")
        ax1.axhline(0.0, color="#666666", linewidth=0.8)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(lbls, fontsize=8)
        ax1.set_title(f"{_period_label(period)}: OFI-Return Correlations", fontsize=9.5)
        ax1.set_ylabel("Pearson r", fontsize=9)

        # Panel 2: Binned OFI_1 vs next dm
        ax2 = axes[row, 2]
        _style_axis(ax2)
        rb = real_ref[period]["ofi_binned_next_dm"]
        ax2.errorbar(rb["x"], rb["y"], yerr=rb["se"], color=REAL_COLOR, marker="o", linewidth=1.8, markersize=4, label="Real")
        # Generated binned OFI_1 at step t -> dm at step t+1 from 64 s cache
        g_ofi = np.concatenate([np.sinh(c["b64_gen_path0"][:, :-1, _FLOW_OFI_1]).ravel() for c in caches[period]])
        g_ndm = np.concatenate([c["b64_gen_path0"][:, 1:, TARGET_DM].ravel() for c in caches[period]])
        edges = np.unique(np.quantile(g_ofi, np.linspace(0.01, 0.99, 13)))
        gx, gy, gse = [], [], []
        for bi in range(len(edges) - 1):
            hi_cmp = g_ofi <= edges[bi + 1] if bi == len(edges) - 2 else g_ofi < edges[bi + 1]
            m = (g_ofi >= edges[bi]) & hi_cmp
            if m.sum() >= 10:
                gx.append(float(g_ofi[m].mean()))
                gy.append(float(g_ndm[m].mean()))
                gse.append(float(g_ndm[m].std() / np.sqrt(m.sum())))
        ax2.errorbar(gx, gy, yerr=gse, color=GAN_COLOR, marker="s", linewidth=1.8, markersize=4, label="GAN (64 s cache)")
        ax2.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        ax2.axvline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        ax2.set_title(f"{_period_label(period)}: OFI_1(t) vs Next dm(t+1)", fontsize=9.5)
        ax2.set_xlabel("OFI_1 at step t (lots)", fontsize=9)
        ax2.set_ylabel("Mean next dm (ticks)", fontsize=9)
        if row == 0:
            ax2.legend(frameon=False, fontsize=8)
    fig.suptitle("Group A: Order-Flow Diagnostics (Imbalance ACF & OFI-Return Link)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a13_order_flow_plots")
    entries.append((p, "Group A: Order-flow imbalance ACF, OFI-return correlation, and binned OFI vs next dm (June & April)"))

    # A14. PIT histogram (20-bin histogram of randomised PIT ranks for dm, dv_ask_1, dv_bid_1)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=True, sharey=True)
    bins_pit = np.linspace(0.0, 1.0, 21)
    for row, period in enumerate(("test", "stress")):
        for col, (key, lbl) in enumerate((("pit_dm", "dm"), ("pit_dv_ask1", "dv_ask_1"), ("pit_dv_bid1", "dv_bid_1"))):
            ax = axes[row, col]
            _style_axis(ax)
            vals = np.concatenate([c[key] for c in caches[period]])
            pit_s = np.sort(vals)
            n = len(pit_s)
            grid_u = np.arange(1, n + 1, dtype=np.float64) / n
            ks_u = float(max(np.max(grid_u - pit_s), np.max(pit_s - (grid_u - 1.0 / n))))
            ax.hist(vals, bins=bins_pit, density=True, color=GAN_COLOR, alpha=0.72, edgecolor="white", linewidth=0.5)
            ax.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=1.2, label="Uniform (calibrated)")
            ax.set_title(f"{_period_label(period)}: PIT({lbl}) (KS={ks_u:.3f})", fontsize=9.5)
            if row == 1:
                ax.set_xlabel("PIT rank in [0, 1]", fontsize=9)
            if col == 0:
                ax.set_ylabel("Density", fontsize=9)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Group A: One-Step Conditional Forecast PIT Histograms (20 Bins, 3 Seeds)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a14_pit_histogram")
    entries.append((p, "Group A: 20-bin PIT calibration histograms for dm, dv_ask_1, and dv_bid_1 (June & April)"))

    # A15. Spread and total depth over 1 h (median and 10-90% band)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.2), sharex=True)
    for col, period in enumerate(("test", "stress")):
        r_sp = caches[period][0]["h1_real_spread"]
        r_dep = caches[period][0]["h1_real_depth"]
        g_sp = np.concatenate([c["h1_gen_spread"] for c in caches[period]], axis=0)
        g_dep = np.concatenate([c["h1_gen_depth"] for c in caches[period]], axis=0)
        # Subsample every 15 steps (30 s) for clean lines
        sl = slice(0, r_sp.shape[1], 15)
        t_min = (np.arange(1, r_sp.shape[1] + 1)[sl] * dt) / 60.0

        for row, (r_arr, g_arr, ylab, title_m) in enumerate(
            ((r_sp, g_sp, "Spread (ticks)", "Spread"), (r_dep, g_dep, "Total depth L1-L10 (lots)", "Total Depth"))
        ):
            ax = axes[row, col]
            _style_axis(ax)
            r10, r50, r90 = np.quantile(r_arr[:, sl], [0.10, 0.50, 0.90], axis=0)
            g10, g50, g90 = np.quantile(g_arr[:, sl], [0.10, 0.50, 0.90], axis=0)
            ax.fill_between(t_min, r10, r90, color=REAL_COLOR, alpha=0.12, label="Real 10-90%")
            ax.plot(t_min, r50, color=REAL_COLOR, linewidth=1.8, label="Real median")
            ax.fill_between(t_min, g10, g90, color=GAN_COLOR, alpha=0.22, label="GAN 10-90%")
            ax.plot(t_min, g50, color=GAN_COLOR, linewidth=1.8, label="GAN median (3 seeds)")
            # Also show mean spread on top row because median spread is 1 tick on FESX
            if row == 0:
                ax.plot(t_min, r_arr[:, sl].mean(axis=0), color=REAL_COLOR, linestyle="--", linewidth=1.3, label="Real mean")
                ax.plot(t_min, g_arr[:, sl].mean(axis=0), color=GAN_COLOR, linestyle="--", linewidth=1.3, label="GAN mean")
            ax.set_title(f"{_period_label(period)}: {title_m} over 1 h", fontsize=10)
            if row == 1:
                ax.set_xlabel("Rollout time (min)", fontsize=9)
            if col == 0:
                ax.set_ylabel(ylab, fontsize=9)
            if col == 0:
                ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    fig.suptitle("Group A: Book Stability Over 1-Hour Rollouts (Median & 10-90% Band, June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "a15_spread_depth_over_1h")
    entries.append((p, "Group A: Spread and total depth median/10-90% bands across 1 h rollouts, Real vs GAN (June & April)"))

    update_figures_index(fig_root / "INDEX.md", "Group A: Generated vs Real", entries)
    return entries


# ---------------------------------------------------------------------------
# Group B: Direction (B1 Price Direction + B2 Trade Direction if available)
# ---------------------------------------------------------------------------


def _direction_metrics(
    real_move: np.ndarray,
    gen_moves: np.ndarray,
    base_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute 3-class (down=-1, flat=0, up=+1) direction probabilities, confusion matrix, accuracy, Brier, log loss."""
    y = np.where(real_move < 0, 0, np.where(real_move == 0, 1, 2))
    probs = np.column_stack(
        [
            np.mean(gen_moves < 0, axis=1),
            np.mean(gen_moves == 0, axis=1),
            np.mean(gen_moves > 0, axis=1),
        ]
    )
    pred = np.argmax(probs, axis=1)
    cm = np.zeros((3, 3), dtype=np.int64)
    for yt, yp in zip(y, pred, strict=True):
        cm[yt, yp] += 1

    # One-hot targets for proper scoring rules
    oh = np.eye(3, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    eps = 1e-6
    p_clip = np.clip(probs, eps, 1.0 - eps)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    logloss = float(-np.mean(np.log(p_clip[np.arange(len(y)), y])))

    bp = np.asarray(base_probs, dtype=np.float64)
    bp_clip = np.clip(bp, eps, 1.0 - eps)
    bp_clip = bp_clip / bp_clip.sum()
    base_brier = float(np.mean(np.sum((bp_clip[None, :] - oh) ** 2, axis=1)))
    base_logloss = float(-np.mean(np.log(bp_clip[y])))

    return {
        "y": y,
        "probs": probs,
        "pred": pred,
        "cm": cm,
        "accuracy": float(np.mean(pred == y)),
        "flat_share": float(np.mean(y == 1)),
        "brier": brier,
        "logloss": logloss,
        "base_brier": base_brier,
        "base_logloss": base_logloss,
    }


def _reliability_bins(probs: np.ndarray, is_class: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, ns = [], [], []
    for i in range(n_bins):
        hi_cmp = probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1]
        m = (probs >= edges[i]) & hi_cmp
        if m.sum() >= 10:
            xs.append(float(probs[m].mean()))
            ys.append(float(is_class[m].mean()))
            ns.append(int(m.sum()))
    return np.asarray(xs), np.asarray(ys), np.asarray(ns)


def plot_group_b(
    run_dirs: list[Path],
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    device: str = "auto",
    res: str = DEFAULT_RES,
) -> list[tuple[Path, str]]:
    """Generate Group B figures: B1 price direction (up/flat/down) and B2 trade direction if available."""
    out_dir = fig_root / "b_direction"
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = cfg.step_s(res)
    horizons_s = (2, 10, 30, 60, 64)
    entries: list[tuple[Path, str]] = []

    caches: dict[str, list[dict[str, Any]]] = {}
    knn_caches: dict[str, dict[str, Any]] = {}
    for period in ("test", "stress"):
        caches[period], knn_caches[period] = _load_caches_for_period(run_dirs, period, cache_dir, device=device)

    # Precompute B1 metrics per period, horizon, model/seed
    scores_summary: dict[str, Any] = {}
    b1_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for period in ("test", "stress"):
        base_rates = json.loads(str(knn_caches[period]["base_rates_json"]))
        scores_summary[period] = {}
        r_cum_all = np.cumsum(caches[period][0]["b64_real_future"][:, :, TARGET_DM], axis=1)
        for hs in horizons_s:
            k_idx = int(round(hs / dt)) - 1
            r_mv = r_cum_all[:, k_idx]
            bp = np.asarray(base_rates[f"{hs}s"], dtype=np.float64)
            gan_res_seeds = [
                _direction_metrics(r_mv, c["b64_gen_cum_dm"][:, :, k_idx], bp) for c in caches[period]
            ]
            # Pool 3-seed paths (192 paths per start) for combined GAN probability forecast
            g_pooled = np.concatenate([c["b64_gen_cum_dm"][:, :, k_idx] for c in caches[period]], axis=1)
            gan_pool = _direction_metrics(r_mv, g_pooled, bp)
            knn_res = _direction_metrics(r_mv, knn_caches[period]["b64_gen_cum_dm"][:, :, k_idx], bp)
            b1_cache[(period, hs)] = {"gan_seeds": gan_res_seeds, "gan_pool": gan_pool, "knn": knn_res}
            scores_summary[period][f"{hs}s"] = {
                "flat_share": gan_pool["flat_share"],
                "gan_acc_mean": float(np.mean([r["accuracy"] for r in gan_res_seeds])),
                "gan_acc_std": float(np.std([r["accuracy"] for r in gan_res_seeds], ddof=1)) if len(gan_res_seeds) > 1 else 0.0,
                "gan_brier": float(np.mean([r["brier"] for r in gan_res_seeds])),
                "gan_logloss": float(np.mean([r["logloss"] for r in gan_res_seeds])),
                "knn_acc": knn_res["accuracy"],
                "knn_brier": knn_res["brier"],
                "knn_logloss": knn_res["logloss"],
                "base_brier": gan_pool["base_brier"],
                "base_logloss": gan_pool["base_logloss"],
            }

    (report_dir / "direction_scores.json").write_text(json.dumps(scores_summary, indent=2) + "\n")

    # B1.1 Confusion matrices (GAN vs k-NN side by side, June & April at 64 s)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
    cls_names = ["Down (<0)", "Flat (=0)", "Up (>0)"]
    for row, period in enumerate(("test", "stress")):
        d64 = b1_cache[(period, 64)]
        for col, (res_d, lbl) in enumerate(((d64["gan_pool"], "GAN (3 seeds)"), (d64["knn"], "k-NN (k=50)"))):
            ax = axes[row, col]
            cm = res_d["cm"]
            row_shares = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(row_shares, vmin=0.0, vmax=1.0, cmap="Blues")
            for i in range(3):
                for j in range(3):
                    val = row_shares[i, j]
                    ax.text(
                        j,
                        i,
                        f"{100 * val:.1f}%\n({cm[i, j]})",
                        ha="center",
                        va="center",
                        color="white" if val > 0.55 else REAL_COLOR,
                        fontsize=8.5,
                    )
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(cls_names, fontsize=8.5)
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(cls_names, fontsize=8.5)
            ax.set_xlabel("Predicted class", fontsize=9)
            if col == 0:
                ax.set_ylabel("Real class", fontsize=9)
            ax.set_title(
                f"{_period_label(period)} — {lbl}\nAcc={100 * res_d['accuracy']:.1f}%, Flat share={100 * res_d['flat_share']:.1f}%",
                fontsize=9.5,
            )
    fig.subplots_adjust(right=0.89, hspace=0.35, wspace=0.22)
    cax = fig.add_axes([0.91, 0.14, 0.02, 0.72])
    fig.colorbar(im, cax=cax, label="Row share")
    fig.suptitle("Group B1: 64 s Price-Direction Confusion Matrices (GAN vs k-NN)", fontsize=12, y=0.98)
    p, _ = _save_fig(fig, out_dir / "b01_confusion_matrix")
    entries.append((p, "Group B1: 64 s price-direction confusion matrices (counts & row shares), GAN vs k-NN (June & April)"))

    # B1.2 Accuracy against horizon (2, 10, 30, 60, 64 s) with coin-flip (1/3) and always-flat reference lines
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    hs_arr = np.array(horizons_s, dtype=np.float64)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        g_mean = [np.mean([r["accuracy"] for r in b1_cache[(period, hs)]["gan_seeds"]]) for hs in horizons_s]
        g_lo = [np.min([r["accuracy"] for r in b1_cache[(period, hs)]["gan_seeds"]]) for hs in horizons_s]
        g_hi = [np.max([r["accuracy"] for r in b1_cache[(period, hs)]["gan_seeds"]]) for hs in horizons_s]
        k_acc = [b1_cache[(period, hs)]["knn"]["accuracy"] for hs in horizons_s]
        flat_r = [b1_cache[(period, hs)]["gan_pool"]["flat_share"] for hs in horizons_s]

        ax.fill_between(hs_arr, g_lo, g_hi, color=GAN_COLOR, alpha=0.22)
        ax.plot(hs_arr, g_mean, color=GAN_COLOR, marker="o", linewidth=2.0, label="GAN (3-seed mean & range)")
        ax.plot(hs_arr, k_acc, color=KNN_COLOR, marker="s", linewidth=1.8, label="k-NN (k=50)")
        ax.plot(hs_arr, flat_r, color=REAL_COLOR, linestyle="--", marker="^", linewidth=1.5, label="Always-predict-flat rate")
        ax.axhline(1.0 / 3.0, color=PERSIST_COLOR, linestyle=":", linewidth=1.3, label="3-class coin flip (33.3%)")
        ax.set_xticks(horizons_s)
        ax.set_ylim(0.25, 0.98)
        ax.set_xlabel("Forecast horizon (s)", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Direction Hit Rate vs Horizon", fontsize=10)
        if col == 0:
            ax.set_ylabel("3-class direction accuracy", fontsize=9)
            ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Group B1: Price-Direction Accuracy Across Horizons (GAN vs k-NN vs Flat/Coin-Flip)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "b02_accuracy_vs_horizon")
    entries.append((p, "Group B1: Price-direction hit rate at 2-64 s for GAN, k-NN, always-flat, and 1/3 coin flip (June & April)"))

    # B1.3 Direction reliability curves (10 bins for P(up), P(down), P(flat) at 10 s and 64 s, June & April)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True, sharey=True)
    for row, period in enumerate(("test", "stress")):
        for col, hs in enumerate((10, 64)):
            ax = axes[row, col]
            _style_axis(ax)
            res_g = b1_cache[(period, hs)]["gan_pool"]
            res_k = b1_cache[(period, hs)]["knn"]
            ax.plot([0, 1], [0, 1], color=REAL_COLOR, linestyle="--", linewidth=1.1, label="Perfect calibration")
            for cls_idx, lbl_c, ccol in (
                (2, "GAN P(up)", GAN_COLOR),
                (0, "GAN P(down)", APRIL_COLOR),
                (1, "GAN P(flat)", VAR_COLOR),
            ):
                gx, gy, _ = _reliability_bins(res_g["probs"][:, cls_idx], (res_g["y"] == cls_idx).astype(np.float64), n_bins=10)
                if len(gx):
                    ax.plot(gx, gy, color=ccol, marker="o", linewidth=1.8, markersize=4.5, label=lbl_c)
            kx_u, ky_u, _ = _reliability_bins(res_k["probs"][:, 2], (res_k["y"] == 2).astype(np.float64), n_bins=10)
            if len(kx_u):
                ax.plot(kx_u, ky_u, color=KNN_COLOR, linestyle=":", marker="x", linewidth=1.4, markersize=4.5, label="k-NN P(up)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(
                f"{_period_label(period)} ({hs} s) — Flat share={100 * res_g['flat_share']:.1f}%",
                fontsize=9.5,
            )
            if row == 1:
                ax.set_xlabel("Predicted probability", fontsize=9)
            if col == 0:
                ax.set_ylabel("Observed frequency", fontsize=9)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group B1: Price-Direction Reliability Curves (P(up), P(down), P(flat))", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "b03_direction_reliability")
    entries.append((p, "Group B1: Direction reliability curves (10 bins for P(up), P(down), P(flat) at 10 s & 64 s, June & April)"))

    # B1.4 Proper scoring rules: Brier score and log loss (GAN vs k-NN vs Base Rate at 10, 60, 64 s)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0))
    eval_hs = (10, 60, 64)
    xs = np.arange(len(eval_hs))
    w_b = 0.24
    for row, (metric, ylab) in enumerate((("brier", "Multiclass Brier score (lower is better)"), ("logloss", "Log loss (lower is better)"))):
        for col, period in enumerate(("test", "stress")):
            ax = axes[row, col]
            _style_axis(ax)
            g_vals = [scores_summary[period][f"{hs}s"][f"gan_{metric}"] for hs in eval_hs]
            k_vals = [scores_summary[period][f"{hs}s"][f"knn_{metric}"] for hs in eval_hs]
            b_vals = [scores_summary[period][f"{hs}s"][f"base_{metric}"] for hs in eval_hs]
            ax.bar(xs - w_b, b_vals, width=w_b, color=PERSIST_COLOR, label="Base rate (train)")
            ax.bar(xs, k_vals, width=w_b, color=KNN_COLOR, label="k-NN (k=50)")
            ax.bar(xs + w_b, g_vals, width=w_b, color=GAN_COLOR, label="GAN (3 seeds)")
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{hs} s" for hs in eval_hs])
            ax.set_title(f"{_period_label(period)}: {metric.capitalize()}", fontsize=10)
            if col == 0:
                ax.set_ylabel(ylab, fontsize=9)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Group B1: Proper Scoring Rules for Price-Direction Forecasts (June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "b04_direction_scores")
    entries.append((p, "Group B1: Brier score and log loss for GAN, k-NN, and training base-rate forecasts (10-64 s, June & April)"))

    # B2. Trade direction (only if Task 1 agreement output exists)
    ts_path = report_dir / "trade_sign_agreement.json"
    if ts_path.is_file():
        entries.extend(_plot_trade_direction_b2(json.loads(ts_path.read_text()), out_dir, id_prefix="b", start_idx=5))
    else:
        print(f"[direction] skipping B2 trade-direction plots ({ts_path} not found; requires Task 1)")

    update_figures_index(fig_root / "INDEX.md", "Group B: Direction (Price & Trade)", entries)
    return entries


def _plot_trade_direction_b2(
    ts_data: dict[str, Any],
    out_dir: Path,
    *,
    id_prefix: str = "b",
    start_idx: int = 5,
) -> list[tuple[Path, str]]:
    """Plot Group B2 trade-direction agreement heatmap and disagreement bars from Task 1 JSON."""
    entries: list[tuple[Path, str]] = []
    tbl = ts_data.get("table_counts") or ts_data.get("confusion_counts")
    if tbl is not None:
        mat = np.asarray(tbl, dtype=np.float64)
        shares = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(shares, vmin=0, vmax=1, cmap="Blues")
        labels = ["Buy (+1)", "Sell (-1)", "Unsigned (0)"]
        for i in range(min(3, mat.shape[0])):
            for j in range(min(3, mat.shape[1])):
                ax.text(j, i, f"{100 * shares[i, j]:.1f}%\n({int(mat[i, j]):,})", ha="center", va="center",
                        color="white" if shares[i, j] > 0.55 else REAL_COLOR, fontsize=8.5)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(labels)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(labels)
        ax.set_xlabel("Pipeline trade_direction")
        ax.set_ylabel("Inferred trade_sign")
        ax.set_title("Group B2: Trade-Direction Agreement (Row Shares)")
        fig.colorbar(im, ax=ax, label="Row share")
        p, _ = _save_fig(fig, out_dir / f"{id_prefix}{start_idx:02d}_trade_direction_heatmap")
        entries.append((p, "Group B2: 3x3 trade-direction agreement heatmap with row shares"))

    bd = ts_data.get("breakdowns") or {}
    if "time_of_day" in bd or "trade_size" in bd:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
        for ax, key, title in ((axes[0], "time_of_day", "Disagreement by Time of Day"), (axes[1], "trade_size", "Disagreement by Trade Size")):
            _style_axis(ax)
            sub = bd.get(key, {})
            if isinstance(sub, dict) and sub:
                ks = list(sub.keys())
                vs = [float(v["disagreement_rate"] if isinstance(v, dict) else v) for v in sub.values()]
                ax.bar(np.arange(len(ks)), vs, color=GAN_COLOR, alpha=0.85)
                ax.set_xticks(np.arange(len(ks)))
                ax.set_xticklabels(ks, rotation=35, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel("Disagreement rate", fontsize=9)
        fig.tight_layout()
        p, _ = _save_fig(fig, out_dir / f"{id_prefix}{start_idx + 1:02d}_trade_direction_disagreements")
        entries.append((p, "Group B2: Trade-direction disagreement rate by time of day and trade size"))
    return entries


# ---------------------------------------------------------------------------
# Group C: Plots from Report Numbers (`figures/c_report/`, no model needed)
# ---------------------------------------------------------------------------


def _scorecard_band(metric: str, val: float | None) -> int:
    """Return quality band: 2 = good (green), 1 = acceptable (amber), 0 = poor (red), -1 = missing."""
    if val is None or not np.isfinite(val):
        return -1
    if metric in ("val_score",):
        return 2 if val <= 0.12 else (1 if val <= 0.22 else 0)
    if metric in ("test_dm_ks", "test_spread_ks", "test_ntrd_ks"):
        return 2 if val <= 0.02 else (1 if val <= 0.06 else 0)
    if metric in ("price_ks", "vol_ks", "ret_64s_ks"):
        return 2 if val <= 0.05 else (1 if val <= 0.10 else 0)
    if metric == "abs_acf_mae":
        return 2 if val <= 0.02 else (1 if val <= 0.04 else 0)
    if metric == "cov80_60s":
        err = abs(val - 0.80)
        return 2 if err <= 0.06 else (1 if err <= 0.12 else 0)
    if metric in ("std_ratio_1h", "depth_drift_1h", "spread_drift_1h"):
        return 2 if 0.80 <= val <= 1.25 else (1 if 0.60 <= val <= 1.75 else 0)
    if metric == "rollout_invalid_pct":
        return 2 if val <= 20.0 else (1 if val <= 40.0 else 0)
    return 1


def plot_group_c(
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    json_dir: Path = DEFAULT_JSON_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    florian_data_path: Path | None = None,
) -> list[tuple[Path, str]]:
    """Generate Group C (10 figures from the evaluation report numbers; requires no model)."""
    out_dir = fig_root / "c_report"
    out_dir.mkdir(parents=True, exist_ok=True)
    records, baselines_by_sr = collect_report_records(
        json_dir=json_dir, report_dir=report_dir, florian_data_path=florian_data_path
    )
    if not records:
        raise FileNotFoundError(f"no *_eval_best.json files found in {json_dir}")

    entries: list[tuple[Path, str]] = []
    main_cfgs = {
        "2s": "sample6m_2s_markov_cn0p05_flowfix",
        "1s": "sample6m_1s_markov_cn0p05_flowfix",
        "0p5s": "sample6m_0p5s_markov_cn0p05_flowfix",
    }

    # C1. Benchmark bars: GAN vs Persistence, VAR(1), k-NN per step size (Split A)
    res_order = ("2s", "1s", "0p5s")
    bench_metrics = (
        ("val_score", "Val Score"),
        ("price_ks", "64 s Price KS"),
        ("vol_ks", "64 s Vol KS"),
        ("abs_acf_mae", "|r| ACF MAE"),
        ("crps_60s", "CRPS 60 s"),
    )
    fig, axes = plt.subplots(len(res_order), len(bench_metrics), figsize=(16.0, 8.6))
    models_spec = (
        ("Persistence", PERSIST_COLOR),
        ("Gaussian VAR(1)", VAR_COLOR),
        ("k-NN (k=50)", KNN_COLOR),
        ("LOB GAN (main)", GAN_COLOR),
    )
    for row, res in enumerate(res_order):
        base = baselines_by_sr.get(("A", res), {})
        gan_runs = [r for r in records if r["split"] == "A" and r["res"] == res and r["config_name"] == main_cfgs[res]]
        for col, (mkey, mtitle) in enumerate(bench_metrics):
            ax = axes[row, col]
            _style_axis(ax)
            vals = []
            errs = []
            colors = []
            for mname, mcol in models_spec:
                colors.append(mcol)
                if mname.startswith("LOB GAN"):
                    vs = [r[mkey] for r in gan_runs if r.get(mkey) is not None]
                    vals.append(float(np.mean(vs)) if vs else np.nan)
                    errs.append(0.5 * (max(vs) - min(vs)) if len(vs) > 1 else 0.0)
                else:
                    v = base.get(mname, {}).get(mkey)
                    vals.append(float(v) if v is not None else np.nan)
                    errs.append(0.0)
            xs = np.arange(len(models_spec))
            ax.bar(xs, vals, yerr=errs, color=colors, capsize=3, alpha=0.88)
            ax.set_xticks(xs)
            ax.set_xticklabels(["Pers.", "VAR", "k-NN", "GAN"], fontsize=8)
            if row == 0:
                ax.set_title(mtitle, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"Step = {res}\nValue", fontsize=9)
    fig.suptitle("Group C1: Benchmark Comparison (LOB GAN vs Baselines across Step Sizes, Split A)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "c01_benchmark_bars")
    entries.append((p, "Group C: Benchmark bars comparing main LOB GAN vs Persistence, VAR(1), and k-NN across 2 s, 1 s, 0.5 s"))

    # C2. Design ladder: GRU -> Markov -> + cond. noise -> + flowfix (2 s Split A, mean and range over seeds)
    ladder_stages = [
        ("GRU\n(base)", [r for r in records if r["split"] == "A" and r["res"] == "2s" and r["family"] == "GRU (baseline)"]),
        ("Markov", [r for r in records if r["split"] == "A" and r["res"] == "2s" and r["family"] == "Markov (cn0)"]),
        ("+ cond.\nnoise 0.05", [r for r in records if r["split"] == "A" and r["res"] == "2s" and r["family"] == "Markov + cn0.05"]),
        ("+ flowfix\n(main)", [r for r in records if r["split"] == "A" and r["res"] == "2s" and r["family"] == "Markov + cn0.05 + flowfix (main)"]),
    ]
    ladder_metrics = (
        ("val_score", "Val Score"),
        ("test_ntrd_ks", "1-Step n_trd KS"),
        ("price_ks", "64 s Price KS"),
        ("vol_ks", "64 s Vol KS"),
        ("std_ratio_1h", "1 h Std Ratio (Gen/Real)"),
    )
    fig, axes = plt.subplots(1, len(ladder_metrics), figsize=(16.5, 4.4))
    xs = np.arange(len(ladder_stages))
    for col, (mkey, mtitle) in enumerate(ladder_metrics):
        ax = axes[col]
        _style_axis(ax)
        means, lo_err, hi_err = [], [], []
        for _, grp in ladder_stages:
            vs = [r[mkey] for r in grp if r.get(mkey) is not None]
            if vs:
                mu = float(np.mean(vs))
                means.append(mu)
                lo_err.append(mu - min(vs))
                hi_err.append(max(vs) - mu)
            else:
                means.append(np.nan)
                lo_err.append(0.0)
                hi_err.append(0.0)
        ax.errorbar(xs, means, yerr=[lo_err, hi_err], color=GAN_COLOR, marker="o", linewidth=2.0, capsize=4)
        for xi, (_, grp) in enumerate(ladder_stages):
            vs = [r[mkey] for r in grp if r.get(mkey) is not None]
            ax.scatter([xi] * len(vs), vs, color=REAL_COLOR, s=22, zorder=5, alpha=0.75)
        if mkey == "std_ratio_1h":
            ax.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for lbl, _ in ladder_stages], fontsize=8.2)
        ax.set_title(mtitle, fontsize=9.8)
    fig.suptitle("Group C2: Design Ladder on Split A (2 s) — Mean and Seed Range", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p, _ = _save_fig(fig, out_dir / "c02_design_ladder")
    entries.append((p, "Group C: Design ladder (GRU -> Markov -> +cond. noise -> +flowfix) with seed mean and min-max range"))

    # C3. Volatility drift curve: generated / real std at 64 s, 5 min, 30 min, 1 h across all runs
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    _style_axis(ax)
    h_keys = ("std_ratio_64s", "std_ratio_5min", "std_ratio_30min", "std_ratio_1h")
    h_x = np.array([64.0, 300.0, 1800.0, 3600.0])
    other_plotted = False
    for r in records:
        ys = [r.get(k) for k in h_keys]
        if any(v is None for v in ys):
            continue
        is_main = r["split"] == "A" and r["res"] == "2s" and r["config_name"] == MAIN_CONFIG_2S
        if is_main:
            ax.plot(h_x, ys, color=GAN_COLOR, marker="o", linewidth=2.4, markersize=5.5,
                    label=f"Main 2s s{r['seed']} (1h={ys[-1]:.2f}x)", zorder=6)
        else:
            ax.plot(h_x, ys, color="#999999", alpha=0.45, linewidth=1.0,
                    label="Other runs" if not other_plotted else None, zorder=2)
            other_plotted = True
    ax.axhspan(0.80, 1.25, color=TARGET_BAND_COLOR, alpha=0.55, label="0.80-1.25 target")
    ax.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=1.1)
    ax.set_xscale("log")
    ax.set_xticks(h_x)
    ax.set_xticklabels(["64 s", "5 min", "30 min", "1 h"])
    ax.set_xlabel("Rollout horizon (log scale)", fontsize=9.5)
    ax.set_ylabel("Horizon return std ratio (Gen / Real)", fontsize=9.5)
    ax.set_title("Group C3: Volatility Drift Across Rollout Horizons (All Runs, Main 2 s Model in Bold)", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "c03_volatility_drift_curve")
    entries.append((p, "Group C: Volatility drift curve (Gen/Real std ratio at 64 s, 5 min, 30 min, 1 h across all runs)"))

    # C4. Seed scatter: validation score against 1 h std ratio across all runs, coloured by family
    families = sorted({r["family"] for r in records})
    cmap_tab = plt.get_cmap("tab10")
    fam_color = {
        fam: (GAN_COLOR if "main" in fam else cmap_tab(i % 10)) for i, fam in enumerate(families)
    }
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    _style_axis(ax)
    for fam in families:
        sub = [r for r in records if r["family"] == fam and r["std_ratio_1h"] is not None]
        if not sub:
            continue
        is_main = "main" in fam
        ax.scatter(
            [r["val_score"] for r in sub],
            [r["std_ratio_1h"] for r in sub],
            color=fam_color[fam],
            s=85 if is_main else 45,
            edgecolors=REAL_COLOR if is_main else "none",
            linewidths=1.0 if is_main else 0.0,
            alpha=0.92 if is_main else 0.78,
            label=fam,
            zorder=5 if is_main else 3,
        )
    ax.axhspan(0.80, 1.25, color=TARGET_BAND_COLOR, alpha=0.45)
    ax.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=0.9)
    ax.set_xlabel("Validation checkpoint score (lower is better)", fontsize=9.5)
    ax.set_ylabel("1 h return std ratio (Gen / Real)", fontsize=9.5)
    ax.set_title(f"Group C4: Validation Score vs 1-Hour Volatility Drift ({len(records)} Runs)", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "c04_seed_scatter")
    entries.append((p, "Group C: Scatter of validation checkpoint score against 1 h std ratio across all evaluated runs"))

    # C5. Early-checkpoint scatter: best step against rollout invalid share across all runs
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    _style_axis(ax)
    for fam in families:
        sub = [r for r in records if r["family"] == fam]
        is_main = "main" in fam
        ax.scatter(
            [r["best_step"] / 1000.0 for r in sub],
            [r["rollout_invalid_pct"] for r in sub],
            color=fam_color[fam],
            s=85 if is_main else 45,
            edgecolors=REAL_COLOR if is_main else "none",
            linewidths=1.0 if is_main else 0.0,
            alpha=0.92 if is_main else 0.78,
            label=fam,
            zorder=5 if is_main else 3,
        )
    xs_all = np.array([r["best_step"] / 1000.0 for r in records])
    ys_all = np.array([r["rollout_invalid_pct"] for r in records])
    rho_step = _safe_spearman(xs_all, ys_all)
    ax.text(
        0.97,
        0.95,
        f"Spearman(best_step, invalid%) = {rho_step:+.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )
    ax.set_xlabel("Selected checkpoint step (thousands)", fontsize=9.5)
    ax.set_ylabel("64 s rollout invalid-book share (%)", fontsize=9.5)
    ax.set_title(f"Group C5: Selected Checkpoint Step vs Rollout Invalid Share ({len(records)} Runs)", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "c05_early_checkpoint_scatter")
    entries.append((p, "Group C: Selected checkpoint step vs 64 s rollout invalid-book share across all runs"))

    # C6. Walk-forward bars: GAN vs k-NN per test month (Split B0-B3)
    b_splits = ("B0", "B1", "B2", "B3")
    wf_metrics = (("price_ks", "64 s Price KS"), ("vol_ks", "64 s Vol KS"), ("crps_60s", "CRPS 60 s"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    xs = np.arange(len(b_splits))
    x_labels = []
    for sp_name in b_splits:
        match = [r for r in records if r["split"] == sp_name and r["config_name"] == MAIN_CONFIG_2S]
        month = match[0]["test_month"] if match else "?"
        x_labels.append(f"{sp_name}\n({month})")
    for col, (mkey, mtitle) in enumerate(wf_metrics):
        ax = axes[col]
        _style_axis(ax)
        gan_ff, gan_pre, knn_v = [], [], []
        for sp_name in b_splits:
            m_ff = [r for r in records if r["split"] == sp_name and r["config_name"] == MAIN_CONFIG_2S]
            m_pre = [r for r in records if r["split"] == sp_name and r["config_name"] == "sample6m_2s_markov_cn0p05"]
            gan_ff.append(m_ff[0][mkey] if m_ff else np.nan)
            gan_pre.append(m_pre[0][mkey] if m_pre else np.nan)
            knn_v.append(baselines_by_sr.get((sp_name, "2s"), {}).get("k-NN (k=50)", {}).get(mkey, np.nan))
        ax.bar(xs - 0.24, knn_v, width=0.24, color=KNN_COLOR, label="k-NN (k=50)")
        ax.bar(xs, gan_pre, width=0.24, color="#7ec4eb", label="GAN cn0.05")
        ax.bar(xs + 0.24, gan_ff, width=0.24, color=GAN_COLOR, label="GAN main (flowfix)")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_title(mtitle, fontsize=10)
        if col == 0:
            ax.set_ylabel("Metric value (lower is better)", fontsize=9)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Group C6: Walk-Forward Split B0-B3 Comparison (GAN vs k-NN per Test Month)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p, _ = _save_fig(fig, out_dir / "c06_walk_forward_bars")
    entries.append((p, "Group C: Walk-forward Split B0-B3 bars comparing GAN vs k-NN per test month"))

    # C7. Stress dumbbell: June vs April per metric (main 2 s model, 3-seed mean)
    main_2s = [r for r in records if r["split"] == "A" and r["res"] == "2s" and r["config_name"] == MAIN_CONFIG_2S]
    dumbbell_specs = (
        ("1-step dm KS", "test_dm_ks", "stress_dm_ks"),
        ("1-step spread KS", "test_spread_ks", "stress_spread_ks"),
        ("64 s Price KS", "price_ks", "stress_price_ks"),
        ("64 s Vol KS", "vol_ks", "stress_vol_ks"),
        ("30 m Final Price KS", "price_ks_30min", "stress_price_ks_30min"),
        ("CRPS 60 s (ticks)", "crps_60s", "stress_crps_60s"),
        ("Cov80 60 s", "cov80_60s", "stress_cov80_60s"),
        ("30 m Depth Drift", "depth_drift_30min", "stress_depth_drift_30min"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    # Split into KS/error panel (0..4) and scale/forecast panel (5..7) so axes are legible
    for ax, sub_specs, title_p in (
        (axes[0], dumbbell_specs[:5], "Distributional KS Metrics"),
        (axes[1], dumbbell_specs[5:], "Forecasting & Drift Metrics"),
    ):
        _style_axis(ax)
        ys_pos = np.arange(len(sub_specs))
        for yi, (lbl, jk, ak) in enumerate(sub_specs):
            jv = [r[jk] for r in main_2s if r.get(jk) is not None]
            av = [r[ak] for r in main_2s if r.get(ak) is not None]
            jm, am = float(np.mean(jv)), float(np.mean(av))
            ax.plot([jm, am], [yi, yi], color="#666666", linewidth=2.0, zorder=2)
            ax.scatter([jm], [yi], color=GAN_COLOR, s=75, zorder=4, label="June test" if yi == 0 else None)
            ax.scatter([am], [yi], color=APRIL_COLOR, s=75, marker="D", zorder=4, label="April stress" if yi == 0 else None)
            ax.text(jm, yi + 0.18, f"{jm:.3f}", ha="center", va="top", fontsize=7.8, color=GAN_COLOR)
            ax.text(am, yi - 0.18, f"{am:.3f}", ha="center", va="bottom", fontsize=7.8, color=APRIL_COLOR)
        ax.set_yticks(ys_pos)
        ax.set_yticklabels([s[0] for s in sub_specs], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title_p, fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Group C7: Stress Dumbbell — June Test vs April Crisis (Main 2 s GAN, 3-Seed Mean)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "c07_stress_dumbbell")
    entries.append((p, "Group C: Stress dumbbell chart comparing June test vs April stress metrics (main 2 s GAN)"))

    # C8. Coverage plot: 80% coverage at 2, 10, and 60 s across models & step sizes
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), sharey=True)
    cov_hs = (2, 10, 60)
    xs = np.arange(len(cov_hs))
    for col, res in enumerate(res_order):
        ax = axes[col]
        _style_axis(ax)
        base = baselines_by_sr.get(("A", res), {})
        gan_runs = [r for r in records if r["split"] == "A" and r["res"] == res and r["config_name"] == main_cfgs[res]]
        for mname, mcol, marker in (
            ("Persistence", PERSIST_COLOR, "^"),
            ("Gaussian VAR(1)", VAR_COLOR, "D"),
            ("k-NN (k=50)", KNN_COLOR, "s"),
        ):
            ys = [base.get(mname, {}).get(f"cov80_{h}s", np.nan) for h in cov_hs]
            ax.plot(xs, ys, color=mcol, marker=marker, linewidth=1.6, label=mname)
        if gan_runs:
            g_mu = [float(np.mean([r[f"cov80_{h}s"] for r in gan_runs])) for h in cov_hs]
            g_lo = [float(np.min([r[f"cov80_{h}s"] for r in gan_runs])) for h in cov_hs]
            g_hi = [float(np.max([r[f"cov80_{h}s"] for r in gan_runs])) for h in cov_hs]
            ax.fill_between(xs, g_lo, g_hi, color=GAN_COLOR, alpha=0.20)
            ax.plot(xs, g_mu, color=GAN_COLOR, marker="o", linewidth=2.2, label="LOB GAN (main)")
        ax.axhline(0.80, color=REAL_COLOR, linestyle="--", linewidth=1.2, label="Nominal 0.80")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{h} s" for h in cov_hs])
        ax.set_ylim(0.15, 1.03)
        ax.set_xlabel("Horizon", fontsize=9)
        ax.set_title(f"Step = {res} (June Test)", fontsize=10)
        if col == 0:
            ax.set_ylabel("Empirical 80% interval coverage", fontsize=9)
            ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Group C8: Empirical 80% Forecast Coverage at 2 s, 10 s, and 60 s", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p, _ = _save_fig(fig, out_dir / "c08_coverage_plot")
    entries.append((p, "Group C: 80% forecast coverage at 2 s, 10 s, and 60 s for main GAN vs baselines (dashed line at 0.80)"))

    # C9. Scorecard heatmap: all runs x metrics coloured by good/acceptable/poor bands
    sc_cols = (
        ("val_score", "Val", "{:.3f}"),
        ("test_dm_ks", "dm KS", "{:.3f}"),
        ("test_ntrd_ks", "n_trd", "{:.3f}"),
        ("price_ks", "Price KS", "{:.3f}"),
        ("vol_ks", "Vol KS", "{:.3f}"),
        ("abs_acf_mae", "|r| ACF", "{:.3f}"),
        ("cov80_60s", "Cov80", "{:.2f}"),
        ("rollout_invalid_pct", "Inv%", "{:.0f}%"),
        ("std_ratio_1h", "1h Std", "{:.2f}"),
        ("depth_drift_1h", "1h Dep", "{:.2f}"),
    )
    ordered = sorted(records, key=lambda r: (r["split"], r["res"], r["val_score"]))
    n_r, n_c = len(ordered), len(sc_cols)
    band_mat = np.full((n_r, n_c), -1, dtype=np.int32)
    for ri, r in enumerate(ordered):
        for ci, (k, _, _) in enumerate(sc_cols):
            band_mat[ri, ci] = _scorecard_band(k, r.get(k))

    from matplotlib.colors import ListedColormap

    cmap_band = ListedColormap(["#eeeeee", "#f8c6c6", "#fde9b4", "#c7ebcb"])
    fig, ax = plt.subplots(figsize=(12.2, max(6.5, 0.30 * n_r + 1.5)))
    ax.imshow(band_mat + 1, cmap=cmap_band, vmin=0, vmax=3, aspect="auto")
    for ri, r in enumerate(ordered):
        for ci, (k, _, fmt) in enumerate(sc_cols):
            v = r.get(k)
            txt = "-" if v is None or not np.isfinite(v) else fmt.format(v)
            ax.text(ci, ri, txt, ha="center", va="center", fontsize=7.2, color=REAL_COLOR)
    row_lbls = [f"{r['split']} {r['res']} | {r['config_name'].replace('sample6m_', '')} s{r['seed']}" for r in ordered]
    ax.set_xticks(np.arange(n_c))
    ax.set_xticklabels([c[1] for c in sc_cols], fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(n_r))
    ax.set_yticklabels(row_lbls, fontsize=7.2)
    ax.set_title(f"Group C9: Run Scorecard Heatmap ({n_r} Runs; Green=Good, Amber=Acceptable, Red=Poor)", fontsize=11)
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "c09_scorecard_heatmap")
    entries.append((p, "Group C: Scorecard heatmap of all evaluated runs x key metrics coloured by quality bands"))

    # C10. Resolution comparison: 0.5 s, 1 s, and 2 s main-model rows
    res_metrics = (
        ("val_score", "Val Score"),
        ("price_ks", "64 s Price KS"),
        ("vol_ks", "64 s Vol KS"),
        ("crps_60s", "CRPS 60 s"),
        ("std_ratio_1h", "1 h Std Ratio"),
        ("ms_per_block", "Speed (ms / 64 s blk)"),
    )
    fig, axes = plt.subplots(1, len(res_metrics), figsize=(16.0, 4.2))
    res_x_order = ("0p5s", "1s", "2s")
    xs = np.arange(len(res_x_order))
    for col, (mkey, mtitle) in enumerate(res_metrics):
        ax = axes[col]
        _style_axis(ax)
        mus, lo_e, hi_e = [], [], []
        for res in res_x_order:
            runs = [r for r in records if r["split"] == "A" and r["res"] == res and r["config_name"] == main_cfgs[res]]
            vs = [r[mkey] for r in runs if r.get(mkey) is not None and np.isfinite(r[mkey])]
            mu = float(np.mean(vs)) if vs else np.nan
            mus.append(mu)
            lo_e.append(mu - min(vs) if len(vs) > 1 else 0.0)
            hi_e.append(max(vs) - mu if len(vs) > 1 else 0.0)
        ax.bar(xs, mus, yerr=[lo_e, hi_e], color=GAN_COLOR, capsize=4, alpha=0.88)
        if mkey == "std_ratio_1h":
            ax.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0.5 s", "1 s", "2 s"], fontsize=9)
        ax.set_title(mtitle, fontsize=9.8)
    fig.suptitle("Group C10: Main-Model Resolution Comparison (0.5 s vs 1 s vs 2 s, Split A)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p, _ = _save_fig(fig, out_dir / "c10_resolution_comparison")
    entries.append((p, "Group C: Main-model comparison across 0.5 s, 1 s, and 2 s resolutions (Split A)"))

    update_figures_index(fig_root / "INDEX.md", "Group C: Report-Number Summaries", entries)
    return entries


# ---------------------------------------------------------------------------
# Group D: Real Data Only (`figures/d_real/`, no model needed)
# ---------------------------------------------------------------------------


def plot_group_d(
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    impact_dir: Path = DEFAULT_IMPACT_DIR,
    split: str = DEFAULT_SPLIT,
    res: str = DEFAULT_RES,
) -> list[tuple[Path, str]]:
    """Generate Group D (real-data-only reference figures) straight from 2 s grids and empirical impact.

    Consumes the exact same `compute_real_reference_facts` output as Group A so shared real curves match identically.
    """
    out_dir = fig_root / "d_real"
    out_dir.mkdir(parents=True, exist_ok=True)
    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    real_ref = {
        period: compute_real_reference_facts(
            sp[period], res=res, cache_path=cache_dir / f"real_ref_split{split}_{res}_{period}.json"
        )
        for period in ("test", "stress")
    }
    entries: list[tuple[Path, str]] = []

    # D1. Real signature plot (June & April, with day-to-day min-max and IQR bands)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    xs = np.array([float(hs) for hs in SIGNATURE_INTERVALS_S])
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        sig = real_ref[period]["signature_plot"]
        rv = np.array([sig[f"{hs}s"]["rv_per_s"] for hs in SIGNATURE_INTERVALS_S])
        lo = np.array([sig[f"{hs}s"]["day_min"] for hs in SIGNATURE_INTERVALS_S])
        hi = np.array([sig[f"{hs}s"]["day_max"] for hs in SIGNATURE_INTERVALS_S])
        q25 = np.array([sig[f"{hs}s"]["day_q25"] for hs in SIGNATURE_INTERVALS_S])
        q75 = np.array([sig[f"{hs}s"]["day_q75"] for hs in SIGNATURE_INTERVALS_S])
        ax.fill_between(xs, lo, hi, color=RANGE_COLOR, alpha=0.30, label="Day min-max")
        ax.fill_between(xs, q25, q75, color=RANGE_COLOR, alpha=0.55, label="Day IQR")
        ax.plot(xs, rv, color=REAL_COLOR, marker="o", linewidth=2.0, markersize=4.5, label="Real mean")
        ax.set_xscale("log")
        ax.set_xlabel("Sampling interval (s, log scale)", fontsize=9)
        ax.set_ylabel("Realised variance / s (ticks^2/s)", fontsize=9)
        ax.set_title(f"{_period_label(period)} ({real_ref[period]['n_days']} days)", fontsize=10)
        if col == 0:
            ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Group D: Real FESX Volatility Signature Plot (2 s Grid)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "d01_real_signature_plot")
    entries.append((p, "Group D: Real FESX signature plot with day-to-day IQR and min-max bands (June & April)"))

    # D2. Real |r| autocorrelation (2 s to 10 min)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    _style_axis(ax)
    for period, col_c, mk in (("test", REAL_COLOR, "o"), ("stress", APRIL_COLOR, "D")):
        d_acf = real_ref[period]["abs_return_acf"]
        ax.plot(d_acf["lags_s"], d_acf["values"], color=col_c, marker=mk, linewidth=2.0, markersize=5, label=_period_label(period))
    ax.set_xscale("log")
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Lag (seconds, log scale)", fontsize=9.5)
    ax.set_ylabel("Autocorrelation of |dm|", fontsize=9.5)
    ax.set_title("Group D: Real FESX Volatility Clustering (|r| Autocorrelation, 2 s to 10 min)", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "d02_real_abs_return_acf")
    entries.append((p, "Group D: Real FESX |r| autocorrelation from 2 s to 10 min (June vs April)"))

    # D3. Real depth profile (mirrored horizontal bars)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    lvls = np.arange(1, L + 1)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        dp = real_ref[period]["depth_profile"]
        bid_m = np.asarray(dp["bid_mean"])
        ask_m = np.asarray(dp["ask_mean"])
        ax.barh(lvls, -bid_m, height=0.62, color=REAL_COLOR, alpha=0.82, label="Bid")
        ax.barh(lvls, ask_m, height=0.62, color="#4a5568", alpha=0.82, label="Ask")
        ax.axvline(0.0, color=REAL_COLOR, linewidth=1.0)
        ax.set_yticks(lvls)
        ax.set_yticklabels([f"L{k}" for k in lvls])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
        ax.set_xlabel("Mean volume (lots)   [Bid left | Ask right]", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Real Average Book Shape", fontsize=10)
        if col == 0:
            ax.set_ylabel("Book level", fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Group D: Real FESX Mirrored Depth Profile (Levels 1-10, June & April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "d03_real_depth_profile")
    entries.append((p, "Group D: Real FESX mirrored depth profile across levels 1-10 (June & April)"))

    # D4. Real intraday seasonality (30-min profile + 4 UTC buckets)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    for col, (mkey, ylab, title_m) in enumerate(
        (("vol_rms", "Step RMS |dm| (ticks)", "Volatility"), ("spread_mean", "Mean spread (ticks)", "Spread"), ("depth_mean", "Mean total depth (lots)", "Total Depth"))
    ):
        ax = axes[col]
        _style_axis(ax)
        for period, col_c, mk in (("test", REAL_COLOR, "o"), ("stress", APRIL_COLOR, "s")):
            s30 = real_ref[period]["intraday_30m"]
            ax.plot(s30["centers_h"], s30[mkey], color=col_c, marker=mk, linewidth=1.8, markersize=4, label=_period_label(period))
        ax.set_xticks([8, 10, 12, 14])
        ax.set_xticklabels(["08:00", "10:00", "12:00", "14:00"])
        ax.set_xlabel("Time of day (UTC)", fontsize=9)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title_m, fontsize=10)
        if col == 0:
            ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Group D: Real FESX Intraday Seasonality (30-Minute UTC Profile, June vs April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p, _ = _save_fig(fig, out_dir / "d04_real_intraday_seasonality")
    entries.append((p, "Group D: Real FESX intraday seasonality of volatility, spread, and depth (June vs April)"))

    # D5. Real VSTOXX relationship (64 s RV & spread vs VSTOXX)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        vx = real_ref[period]["vstoxx"]
        ax.scatter(vx["sample_vx"], vx["sample_rv64"], color=REAL_COLOR, alpha=0.12, s=8, rasterized=True)
        ax.plot(vx["bin_vx"], vx["bin_rv64"], color=REAL_COLOR, marker="o", linewidth=2.0,
                label=f"64 s RV (rho={vx['spearman_vx_rv']:+.3f})")
        ax.set_xlabel("VSTOXX level (vol points)", fontsize=9)
        ax.set_ylabel("64 s realised volatility (ticks)", fontsize=9)
        ax.set_title(f"{_period_label(period)} (n={vx['n_valid']:,} blocks, rho_sp={vx['spearman_vx_spread']:+.3f})", fontsize=9.8)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Group D: Real FESX 64 s Volatility vs VSTOXX Level", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "d05_real_vstoxx_relationship")
    entries.append((p, "Group D: Real FESX 64 s realised volatility against VSTOXX level (June & April)"))

    # D6. Real spread-state shares
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    _style_axis(ax)
    cats = ["June Test", "April Stress"]
    dicts = [real_ref["test"]["spread_shares"], real_ref["stress"]["spread_shares"]]
    s1 = np.array([d["spread_1"] for d in dicts])
    s2 = np.array([d["spread_2"] for d in dicts])
    s3 = np.array([d["spread_3plus"] for d in dicts])
    xs = np.arange(2)
    ax.bar(xs, s1, width=0.45, color="#2b6cb0", label="1 tick")
    ax.bar(xs, s2, width=0.45, bottom=s1, color="#ed8936", label="2 ticks")
    ax.bar(xs, s3, width=0.45, bottom=s1 + s2, color="#c53030", label="3+ ticks")
    for xi, v1 in enumerate(s1):
        ax.text(xi, v1 / 2, f"{100 * v1:.1f}%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of 2 s steps", fontsize=9.5)
    ax.set_title("Group D: Real FESX Spread-State Shares (June vs April)", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "d06_real_spread_shares")
    entries.append((p, "Group D: Real FESX spread-state shares (1, 2, 3+ ticks; June vs April)"))

    # D7. Real order-flow plots (imbalance ACF + binned OFI vs next dm)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    ax0, ax1 = axes
    _style_axis(ax0)
    _style_axis(ax1)
    for period, col_c, mk in (("test", REAL_COLOR, "o"), ("stress", APRIL_COLOR, "s")):
        imb = real_ref[period]["imbalance_acf"]
        ax0.plot(imb["lags"], imb["values"], color=col_c, marker=mk, linewidth=2.0, label=_period_label(period))
        ob = real_ref[period]["ofi_binned_next_dm"]
        ax1.errorbar(ob["x"], ob["y"], yerr=ob["se"], color=col_c, marker=mk, linewidth=1.8, markersize=4.5, label=_period_label(period))
    ax0.set_xlabel("Lag (2 s steps)", fontsize=9)
    ax0.set_ylabel("Book-imbalance autocorrelation", fontsize=9)
    ax0.set_title("Real Book-Imbalance Autocorrelation", fontsize=10)
    ax0.legend(frameon=False, fontsize=8.5)
    ax1.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax1.axvline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax1.set_xlabel("OFI_1 at step t (lots)", fontsize=9)
    ax1.set_ylabel("Mean next dm(t+1) (ticks)", fontsize=9)
    ax1.set_title("Real OFI_1(t) vs Next Price Move dm(t+1)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Group D: Real FESX Order-Flow Reference Curves (June vs April)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p, _ = _save_fig(fig, out_dir / "d07_real_order_flow")
    entries.append((p, "Group D: Real FESX book-imbalance ACF and binned OFI_1 vs next mid move (June vs April)"))

    # D8. Real empirical market impact curve (from Task 3 Part A output)
    emp_test_p = impact_dir / "empirical_test.json"
    emp_stress_p = impact_dir / "empirical_stress.json"
    if emp_test_p.is_file() and emp_stress_p.is_file():
        emp_data = {"test": json.loads(emp_test_p.read_text()), "stress": json.loads(emp_stress_p.read_text())}
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), sharey=True)
        cmap = plt.get_cmap("viridis")
        for col, period in enumerate(("test", "stress")):
            ax = axes[col]
            _style_axis(ax)
            d_emp = emp_data[period]
            horizons = d_emp.get("horizons_s", [0, 2, 6, 10, 30, 60])
            all_rows = d_emp.get("by_bucket") or {}
            if isinstance(all_rows, dict):
                bucket_names = list(all_rows.keys())
                for bi, bname in enumerate(bucket_names):
                    binfo = all_rows[bname]
                    h_dict = binfo.get("horizons", binfo)
                    means, lo_ci, hi_ci = [], [], []
                    hs_plot = []
                    for h in horizons:
                        hk = f"{h}s" if f"{h}s" in h_dict else str(h)
                        if hk in h_dict and isinstance(h_dict[hk], dict):
                            hs_plot.append(float(h))
                            means.append(float(h_dict[hk]["mean"]))
                            lo_ci.append(float(h_dict[hk].get("ci95_lo", h_dict[hk]["mean"])))
                            hi_ci.append(float(h_dict[hk].get("ci95_hi", h_dict[hk]["mean"])))
                    if hs_plot:
                        c_line = cmap(bi / max(len(bucket_names) - 1, 1))
                        n_ev = int(binfo.get("n_events", 0))
                        ls = "-" if (not n_ev or n_ev >= 200) else "--"
                        ax.plot(hs_plot, means, color=c_line, linestyle=ls, marker="o", linewidth=1.6, markersize=3.5,
                                label=f"{bname} (n={n_ev:,})" if n_ev else bname)
                        ax.fill_between(hs_plot, lo_ci, hi_ci, color=c_line, alpha=0.10)
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            ax.set_xlabel("Horizon after trade step (s)", fontsize=9)
            ax.set_title(f"{_period_label(period)}: Empirical Price Move After Trades", fontsize=10)
            if col == 0:
                ax.set_ylabel("Signed mid move E[sign(Q)(m_{k+h}-m_{k-1})] (ticks)", fontsize=9)
            ax.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="#dddddd", fontsize=7.2, loc="upper left", ncol=2)
        y_lo, y_hi = axes[0].get_ylim()
        axes[0].set_ylim(y_lo, y_hi * 1.22)
        fig.suptitle("Group D: Real Empirical Market-Impact Curves by Signed-Volume Bucket (June & April)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        p, _ = _save_fig(fig, out_dir / "d08_real_empirical_impact")
        entries.append((p, "Group D: Real empirical price move after trades by signed-volume bucket and horizon (June & April)"))
    else:
        print(f"[real] empirical impact JSONs not found in {impact_dir}; skipping real_empirical_impact")

    update_figures_index(fig_root / "INDEX.md", "Group D: Real Data Only", entries)
    return entries


# ---------------------------------------------------------------------------
# Group E: Why the Simulator Drifts (`figures/e_drift/`)
# ---------------------------------------------------------------------------


def _fit_power_law_slope(h_vals: np.ndarray, var_vals: np.ndarray) -> float:
    m = (h_vals > 0) & (var_vals > 0) & np.isfinite(var_vals)
    if m.sum() < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(h_vals[m]), np.log(var_vals[m]), 1)
    return float(slope)


def _trailing_rv(dm: np.ndarray, window_steps: int) -> np.ndarray:
    """Compute trailing window RMS sqrt(sum dm^2) along axis=1 for shape (N, H)."""
    dm2 = dm * dm
    cs = np.concatenate([np.zeros((dm.shape[0], 1), dtype=np.float64), np.cumsum(dm2, axis=1)], axis=1)
    idx = np.arange(1, dm.shape[1] + 1)
    lo = np.maximum(0, idx - window_steps)
    win_sum = cs[:, idx] - cs[:, lo]
    return np.sqrt(np.maximum(win_sum, 0.0))


def plot_group_e(
    run_dirs: list[Path],
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    json_dir: Path = DEFAULT_JSON_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    device: str = "auto",
    res: str = DEFAULT_RES,
) -> list[tuple[Path, str]]:
    """Generate Group E (5 drift-diagnosis figures + frozen-RV confirmation and Markdown summary)."""
    out_dir = fig_root / "e_drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = cfg.step_s(res)
    k_300 = int(round(300.0 / dt))
    entries: list[tuple[Path, str]] = []

    caches: dict[str, list[dict[str, Any]]] = {}
    for period in ("test", "stress"):
        caches[period], _ = _load_caches_for_period(run_dirs, period, cache_dir, device=device)

    diag: dict[str, Any] = {}

    # E1. Variance growth curve: Var(mid(t+h) - mid(t)) vs h = 1..1800 on log-log axes (Real, GAN, GAN frozen-RV)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=False)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        r_dm = caches[period][0]["h1_real_dm"].astype(np.float64)
        h_len = r_dm.shape[1]
        # Log-spaced horizon grid covering 1..h_len cleanly
        h_grid = np.unique(np.concatenate([np.arange(1, 21), np.geomspace(20, h_len, 60).round().astype(int)]))
        h_sec = h_grid * dt

        r_cum = np.cumsum(r_dm, axis=1)
        r_var = np.var(r_cum[:, h_grid - 1], axis=0)
        slope_r = _fit_power_law_slope(h_sec, r_var)

        g_vars, f_vars = [], []
        for si, c in enumerate(caches[period]):
            gc = np.cumsum(c["h1_gen_dm"].astype(np.float64), axis=1)
            gv = np.var(gc[:, h_grid - 1], axis=0)
            g_vars.append(gv)
            ax.plot(h_sec, gv, color=SEED_COLORS[si % len(SEED_COLORS)], alpha=0.40, linewidth=1.1)
            fc = np.cumsum(c["h1_frozen_gen_dm"].astype(np.float64), axis=1)
            f_vars.append(np.var(fc[:, h_grid - 1], axis=0))

        g_mean = np.mean(g_vars, axis=0)
        f_mean = np.mean(f_vars, axis=0)
        slope_g = _fit_power_law_slope(h_sec, g_mean)
        slope_f = _fit_power_law_slope(h_sec, f_mean)
        std_ratio_1h = float(np.sqrt(g_mean[-1] / max(r_var[-1], 1e-12)))
        std_ratio_1h_frozen = float(np.sqrt(f_mean[-1] / max(r_var[-1], 1e-12)))

        # Find first horizon where GAN std/real std exceeds 1.25x
        ratio_curve = np.sqrt(g_mean / np.maximum(r_var, 1e-12))
        over = np.where(ratio_curve > 1.25)[0]
        onset_s = float(h_sec[over[0]]) if len(over) else None

        diag[period] = {
            "slope_real": slope_r,
            "slope_gan": slope_g,
            "slope_frozen_rv": slope_f,
            "std_ratio_1h_gan": std_ratio_1h,
            "std_ratio_1h_frozen_rv": std_ratio_1h_frozen,
            "drift_onset_1p25x_s": onset_s,
        }

        ax.plot(h_sec, r_var, color=REAL_COLOR, linewidth=2.2, label=f"Real (slope={slope_r:.2f})")
        ax.plot(h_sec, g_mean, color=GAN_COLOR, linewidth=2.2, label=f"GAN 3-seed (slope={slope_g:.2f}, 1h={std_ratio_1h:.2f}x)")
        ax.plot(
            h_sec,
            f_mean,
            color=FROZEN_RV_COLOR,
            linestyle="--",
            linewidth=2.0,
            label=f"GAN frozen RV (slope={slope_f:.2f}, 1h={std_ratio_1h_frozen:.2f}x)",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Horizon h (seconds, log scale)", fontsize=9)
        ax.set_ylabel("Var(mid(t+h) - mid(t)) (ticks^2)", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Cumulative Return Variance Growth", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group E1: Variance Growth Curve on Log-Log Axes (Real vs GAN vs Frozen-RV Test)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "e01_variance_growth_curve")
    entries.append((p, "Group E: Log-log variance growth curve Var(mid(t+h)-mid(t)) with power-law slopes and frozen-RV feedback test"))

    # E2. Per-step volatility along the rollout (steps 1, 100, 500, 1800 + smooth trajectory)
    key_steps = (1, 100, 500, 1800)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.2))
    for col, period in enumerate(("test", "stress")):
        r_dm = caches[period][0]["h1_real_dm"].astype(np.float64)
        g_dm = np.concatenate([c["h1_gen_dm"].astype(np.float64) for c in caches[period]], axis=0)
        f_dm = np.concatenate([c["h1_frozen_gen_dm"].astype(np.float64) for c in caches[period]], axis=0)
        h_len = r_dm.shape[1]
        steps_ok = [s for s in key_steps if s <= h_len]

        # Top: bars at steps 1, 100, 500, 1800 (averaged over small +/-5 step window around step for low variance)
        ax_b = axes[0, col]
        _style_axis(ax_b)
        r_stds, g_stds, f_stds = [], [], []
        for s in steps_ok:
            lo = max(0, s - 1 - 5)
            hi = min(h_len, s - 1 + 6)
            r_stds.append(float(r_dm[:, lo:hi].std()))
            g_stds.append(float(g_dm[:, lo:hi].std()))
            f_stds.append(float(f_dm[:, lo:hi].std()))
        diag[period]["per_step_std"] = {
            f"step_{s}": {"real": rs, "gan": gs, "frozen_rv": fs}
            for s, rs, gs, fs in zip(steps_ok, r_stds, g_stds, f_stds, strict=True)
        }
        xs = np.arange(len(steps_ok))
        ax_b.bar(xs - 0.25, r_stds, width=0.25, color=REAL_COLOR, label="Real")
        ax_b.bar(xs, g_stds, width=0.25, color=GAN_COLOR, label="GAN (3 seeds)")
        ax_b.bar(xs + 0.25, f_stds, width=0.25, color=FROZEN_RV_COLOR, label="GAN frozen RV")
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels([f"Step {s}\n({s * dt / 60:.1f}m)" for s in steps_ok], fontsize=8.5)
        ax_b.set_title(f"{_period_label(period)}: One-Step Std at Key Steps", fontsize=10)
        if col == 0:
            ax_b.set_ylabel("Std of one-step dm (ticks)", fontsize=9)
            ax_b.legend(frameon=False, fontsize=8)

        # Bottom: binned trajectory over the full 1 h rollout (30-step = 1 min bins)
        ax_t = axes[1, col]
        _style_axis(ax_t)
        win = 30
        n_b = h_len // win
        t_min = (np.arange(n_b) + 0.5) * (win * dt / 60.0)
        r_tr = [float(r_dm[:, i * win : (i + 1) * win].std()) for i in range(n_b)]
        g_tr = [float(g_dm[:, i * win : (i + 1) * win].std()) for i in range(n_b)]
        f_tr = [float(f_dm[:, i * win : (i + 1) * win].std()) for i in range(n_b)]
        ax_t.plot(t_min, r_tr, color=REAL_COLOR, linewidth=1.8, label="Real")
        ax_t.plot(t_min, g_tr, color=GAN_COLOR, linewidth=1.8, label="GAN")
        ax_t.plot(t_min, f_tr, color=FROZEN_RV_COLOR, linestyle="--", linewidth=1.7, label="GAN frozen RV")
        ax_t.set_xlabel("Rollout time (min)", fontsize=9)
        ax_t.set_title(f"{_period_label(period)}: Per-Step Volatility Trajectory", fontsize=10)
        if col == 0:
            ax_t.set_ylabel("Std(dm) in 1-min bin (ticks)", fontsize=9)
    fig.suptitle("Group E2: Per-Step Volatility Along 1-Hour Rollouts (Steps 1, 100, 500, 1800 & Trajectory)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "e02_per_step_volatility")
    entries.append((p, "Group E: One-step dm volatility at steps 1, 100, 500, 1800 and 1-min trajectory (Real vs GAN vs frozen RV)"))

    # E3. Context feedback trace: recomputed rv_300 inside rollouts vs real rv_300 over the hour
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        r_rv = caches[period][0]["h1_real_rv300"].astype(np.float64)
        g_rv = np.concatenate([c["h1_gen_rv300"].astype(np.float64) for c in caches[period]], axis=0)
        f_dm = np.concatenate([c["h1_frozen_gen_dm"].astype(np.float64) for c in caches[period]], axis=0)
        f_rv_realised = _trailing_rv(f_dm, k_300)

        sl = slice(0, r_rv.shape[1], 15)
        t_min = (np.arange(1, r_rv.shape[1] + 1)[sl] * dt) / 60.0
        r10, r50, r90 = np.quantile(r_rv[:, sl], [0.10, 0.50, 0.90], axis=0)
        g10, g50, g90 = np.quantile(g_rv[:, sl], [0.10, 0.50, 0.90], axis=0)
        f50 = np.quantile(f_rv_realised[:, sl], 0.50, axis=0)

        diag[period]["rv300_end_ratio_median"] = float(g50[-1] / max(r50[-1], 1e-12))
        diag[period]["rv300_end_ratio_p90"] = float(g90[-1] / max(r90[-1], 1e-12))
        diag[period]["rv300_frozen_end_ratio_median"] = float(f50[-1] / max(r50[-1], 1e-12))

        ax.fill_between(t_min, r10, r90, color=REAL_COLOR, alpha=0.12, label="Real 10-90%")
        ax.plot(t_min, r50, color=REAL_COLOR, linewidth=2.0, label="Real rv_300 median")
        ax.fill_between(t_min, g10, g90, color=GAN_COLOR, alpha=0.22, label="GAN 10-90%")
        ax.plot(t_min, g50, color=GAN_COLOR, linewidth=2.0, label="GAN recomputed rv_300 median")
        ax.plot(t_min, f50, color=FROZEN_RV_COLOR, linestyle="--", linewidth=1.8, label="Frozen-RV realised rv_300 median")
        ax.set_xlabel("Rollout time (min)", fontsize=9)
        ax.set_ylabel("5-min realised volatility rv_300 (ticks)", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Context Feedback Trace (rv_300)", fontsize=10)
        if col == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group E3: Recomputed Context rv_300 Inside 1-Hour Rollouts vs Real Range", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "e03_context_feedback_trace")
    entries.append((p, "Group E: Recomputed context rv_300 median and 10-90% band over 1 h rollouts vs real range"))

    # E4. Condition-noise sweep: 1 h std ratio vs noise level (0, 0.02, 0.05, 0.1)
    records, _ = collect_report_records(json_dir=json_dir, report_dir=report_dir)
    sweep_levels = (0.0, 0.02, 0.05, 0.10)
    # Match Markov 2 s Split A runs (excluding noctx/noflow ablations)
    ff_by_cn: dict[float, list[float]] = {lv: [] for lv in sweep_levels}
    pre_by_cn: dict[float, list[float]] = {lv: [] for lv in sweep_levels}
    for r in records:
        if r["split"] != "A" or r["res"] != "2s" or r["use_history"]:
            continue
        if "noctx" in r["stem"].lower() or "noflow" in r["stem"].lower():
            continue
        cn = r["cond_noise"]
        sr = r.get("std_ratio_1h")
        if sr is None:
            continue
        matched = min(sweep_levels, key=lambda lv: abs(lv - cn))
        if abs(matched - cn) < 1e-4:
            if r["discrete_flow"]:
                ff_by_cn[matched].append(sr)
            else:
                pre_by_cn[matched].append(sr)

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    _style_axis(ax)
    for series_dict, col_c, mk, lbl in (
        (ff_by_cn, GAN_COLOR, "o", "Markov + flowfix (main)"),
        (pre_by_cn, KNN_COLOR, "s", "Markov (pre-flowfix)"),
    ):
        xs_p, mus, los, his = [], [], [], []
        for lv in sweep_levels:
            vs = series_dict[lv]
            if vs:
                mu = float(np.mean(vs))
                xs_p.append(lv)
                mus.append(mu)
                los.append(mu - min(vs))
                his.append(max(vs) - mu)
                ax.scatter([lv] * len(vs), vs, color=col_c, s=30, alpha=0.65, zorder=5)
        if xs_p:
            ax.errorbar(xs_p, mus, yerr=[los, his], color=col_c, marker=mk, linewidth=2.0, capsize=4, label=lbl)

    missing_lvs = [lv for lv in sweep_levels if not ff_by_cn[lv]]
    if missing_lvs:
        for lv in missing_lvs:
            ax.axvline(lv, color="#aaaaaa", linestyle=":", linewidth=1.0)
        miss_txt = ", ".join(f"{lv:.2g}" for lv in missing_lvs)
        ax.text(
            0.98,
            0.95,
            f"Pending GPU training configs created for cn = {miss_txt}\n(configs/sample6m_2s_markov_cn0p02/cn0p1_flowfix.yaml)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff8e1", "edgecolor": "#e0c068"},
        )
    ax.axhspan(0.80, 1.25, color=TARGET_BAND_COLOR, alpha=0.5, label="0.80-1.25 target")
    ax.axhline(1.0, color=REAL_COLOR, linestyle="--", linewidth=1.0)
    ax.set_xticks(sweep_levels)
    ax.set_xticklabels([f"{lv:.2g}" for lv in sweep_levels])
    ax.set_xlabel("Condition noise std", fontsize=9.5)
    ax.set_ylabel("1 h return std ratio (Gen / Real)", fontsize=9.5)
    ax.set_title("Group E4: Condition-Noise Sweep — 1-Hour Volatility Drift Ratio (Split A, 2 s)", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "e04_condition_noise_sweep")
    entries.append((p, "Group E: Condition-noise sweep (1 h std ratio vs noise level 0, 0.02, 0.05, 0.1)"))

    # E5. Which values get fixed: per-variable share needing projection across all 45 columns
    fig, axes = plt.subplots(2, 1, figsize=(15.5, 7.6), sharex=True)
    xs = np.arange(len(TARGET_COL_NAMES))
    group_colors = (
        ["#e53e3e"]  # dm parity
        + ["#dd6b20"]  # spread
        + ["#d69e2e"] * (L - 1)  # ask gaps
        + ["#b7791f"] * (L - 1)  # bid gaps
        + ["#3182ce"] * L  # ask vols
        + ["#2b6cb0"] * L  # bid vols
        + ["#38a169"] * 5  # flows
    )
    for row, period in enumerate(("test", "stress")):
        ax = axes[row]
        _style_axis(ax)
        tot_adj = sum(c["h1_per_col_adjusted"].astype(np.float64) for c in caches[period])
        tot_steps = sum(float(c["h1_n_proj_steps"]) for c in caches[period])
        tot_inv = sum(float(c["h1_n_invalid_books"]) for c in caches[period])
        rates_pct = 100.0 * tot_adj / max(tot_steps, 1.0)
        top_idx = np.argsort(-rates_pct)[:5]
        diag[period]["invalid_book_rate_1h_pct"] = 100.0 * tot_inv / max(tot_steps, 1.0)
        diag[period]["top_projected_vars"] = [
            {"var": TARGET_COL_NAMES[int(i)], "rate_pct": round(float(rates_pct[i]), 3)} for i in top_idx
        ]
        ax.bar(xs, rates_pct, color=group_colors, alpha=0.88)
        for i in top_idx[:4]:
            if rates_pct[i] > 0.1:
                ax.text(i, rates_pct[i], f"{rates_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_ylabel("Steps needing projection (%)", fontsize=9)
        ax.set_title(
            f"{_period_label(period)}: Per-Variable Projection Rate (Overall invalid-book rate = {100 * tot_inv / max(tot_steps, 1):.1f}%)",
            fontsize=10,
        )
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(TARGET_COL_NAMES, rotation=60, ha="right", fontsize=7.5)
    axes[1].set_xlabel("Target variable (Y = [dm, spread, gaps, volumes, flows])", fontsize=9)
    fig.suptitle("Group E5: Share of Rollout Steps Needing Projection per Book/Flow Variable (3 Seeds)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "e05_projection_by_variable")
    entries.append((p, "Group E: Per-variable projection/clamping rate across all 45 target columns (June & April)"))

    # Write concise drift diagnosis summary naming likely cause(s) quantitatively
    diag_lines = [
        "# 1-Hour Volatility Drift Diagnosis (Group E)",
        "",
        "Automated diagnostics from 800 x 1 h rollouts across 3 seeds of `sample6m_2s_markov_cn0p05_flowfix` (Split A).",
        "",
        "| Period | Real Var Slope | GAN Var Slope | Frozen-RV Slope | 1h Std Ratio (GAN) | 1h Std Ratio (Frozen RV) | rv_300 End Median Ratio | 1h Invalid Book % | Top Projected Variable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for period in ("test", "stress"):
        dp = diag[period]
        top_v = dp["top_projected_vars"][0]
        diag_lines.append(
            f"| {_period_label(period)} | {dp['slope_real']:.2f} | {dp['slope_gan']:.2f} | "
            f"{dp['slope_frozen_rv']:.2f} | {dp['std_ratio_1h_gan']:.2f}x | {dp['std_ratio_1h_frozen_rv']:.2f}x | "
            f"{dp['rv300_end_ratio_median']:.2f}x | {dp['invalid_book_rate_1h_pct']:.1f}% | "
            f"`{top_v['var']}` ({top_v['rate_pct']:.2f}%) |"
        )
    t_diag = diag["test"]
    fb_drop = t_diag["std_ratio_1h_gan"] - t_diag["std_ratio_1h_frozen_rv"]
    cause = (
        "volatility feedback loop through recomputed `rv_300`/`rv_600` (freezing RV reduces 1 h std ratio "
        f"from {t_diag['std_ratio_1h_gan']:.2f}x to {t_diag['std_ratio_1h_frozen_rv']:.2f}x)"
        if fb_drop > 0.15
        else (
            "super-diffusive autocorrelation / compounding drift rather than solely `rv_300` feedback "
            f"(freezing RV changes 1 h std ratio from {t_diag['std_ratio_1h_gan']:.2f}x to {t_diag['std_ratio_1h_frozen_rv']:.2f}x)"
        )
    )
    diag_lines += [
        "",
        f"- **Primary drift mechanism (June)**: {cause}.",
        f"- **Condition-noise sweep**: `cn=0` (flowfix s42: {ff_by_cn[0.0][0]:.2f}x; pre-flowfix mean: {np.mean(pre_by_cn[0.0]):.2f}x) -> "
        f"`cn=0.05` (flowfix mean: {np.mean(ff_by_cn[0.05]):.2f}x; pre-flowfix mean: {np.mean(pre_by_cn[0.05]):.2f}x). "
        f"Configs for `cn=0.02` and `cn=0.1` are ready in `configs/` to complete the sweep on GPU.",
        f"- **Projection culprits (June)**: "
        + ", ".join(f"`{v['var']}` ({v['rate_pct']:.2f}%)" for v in t_diag["top_projected_vars"][:5])
        + ".",
    ]
    (report_dir / "drift_diagnosis.md").write_text("\n".join(diag_lines) + "\n")
    (report_dir / "drift_diagnosis.json").write_text(json.dumps(diag, indent=2) + "\n")

    update_figures_index(fig_root / "INDEX.md", "Group E: Drift Diagnosis", entries)
    return entries


# ---------------------------------------------------------------------------
# Group F: Where and When It Fails (`figures/f_failure/`)
# ---------------------------------------------------------------------------


def _compute_extrapolation_percentiles(
    train_days: list[DayArrays],
    eval_blocks: np.ndarray,
    *,
    block_steps: int,
) -> dict[str, np.ndarray]:
    """Return full array of training-ECDF percentiles in [0, 100] for spread, depth, and 64 s RV."""
    stride = max(block_steps // 2, 1)
    tr_sp, tr_dep, tr_rv = [], [], []
    for arr in train_days:
        n = len(arr)
        if n < block_steps:
            continue
        sp_s = arr.raw_step[:, TARGET_SPREAD]
        dep_s = arr.raw_step[:, TARGET_VOL].sum(axis=1)
        dm2_s = arr.raw_step[:, TARGET_DM] ** 2
        c_sp = np.concatenate(([0.0], np.cumsum(sp_s)))
        c_dep = np.concatenate(([0.0], np.cumsum(dep_s)))
        c_dm2 = np.concatenate(([0.0], np.cumsum(dm2_s)))
        starts = np.arange(0, n - block_steps + 1, stride)
        ends = starts + block_steps
        tr_sp.append((c_sp[ends] - c_sp[starts]) / block_steps)
        tr_dep.append((c_dep[ends] - c_dep[starts]) / block_steps)
        tr_rv.append(np.sqrt(np.maximum(c_dm2[ends] - c_dm2[starts], 0.0)))

    train_ref = {
        "Spread": np.sort(np.concatenate(tr_sp)),
        "Total Depth": np.sort(np.concatenate(tr_dep)),
        "64 s RV": np.sort(np.concatenate(tr_rv)),
    }
    eval_map = {
        "Spread": eval_blocks[:, :, TARGET_SPREAD].mean(axis=1),
        "Total Depth": eval_blocks[:, :, TARGET_VOL].sum(axis=-1).mean(axis=1),
        "64 s RV": np.sqrt(np.sum(eval_blocks[:, :, TARGET_DM] ** 2, axis=1)),
    }
    return {
        name: 100.0 * np.searchsorted(ref, eval_map[name], side="right") / max(len(ref), 1)
        for name, ref in train_ref.items()
    }


def plot_group_f(
    run_dirs: list[Path],
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    split: str = DEFAULT_SPLIT,
    res: str = DEFAULT_RES,
) -> list[tuple[Path, str]]:
    """Generate Group F (5 failure-mode figures: 121-day timeline, stress deciles, extrapolation, reliability, CRPS)."""
    out_dir = fig_root / "f_failure"
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = cfg.step_s(res)
    w = cfg.block_steps(res)
    entries: list[tuple[Path, str]] = []

    caches: dict[str, list[dict[str, Any]]] = {}
    knn_caches: dict[str, dict[str, Any]] = {}
    for period in ("test", "stress"):
        caches[period], knn_caches[period] = _load_caches_for_period(run_dirs, period, cache_dir, device=device)

    # F1. Error timeline: per-day 64 s price KS and 60 s Cov80 across all 121 days + VSTOXX overlay
    tl_path = build_daily_timeline_cache(run_dirs[0], cache_dir=cache_dir, device=device)
    tl_rows = json.loads(tl_path.read_text())["days"]
    tl_dates = [pd.Timestamp(r["day"]) for r in tl_rows]
    tl_pks = np.array([r["price_ks"] for r in tl_rows], dtype=np.float64)
    tl_cov = np.array([r["cov80_60s"] for r in tl_rows], dtype=np.float64)
    tl_vx = np.array([r["vstoxx_mean"] if r["vstoxx_mean"] is not None else np.nan for r in tl_rows], dtype=np.float64)
    tl_splits = [r["split"] for r in tl_rows]

    fig, axes = plt.subplots(2, 1, figsize=(14.0, 6.8), sharex=True)
    split_shades = {
        "train": ("#e2e8f0", "Train (in-sample)"),
        "val": ("#fef3c7", "Validation"),
        "stress": ("#fed7d7", "April Stress"),
        "test": ("#c6f6d5", "June Test"),
    }
    for ax_i, (ax, series, ylab, title_p) in enumerate(
        (
            (axes[0], tl_pks, "64 s Price KS (lower is better)", "Daily 64 s Price KS vs VSTOXX"),
            (axes[1], tl_cov, "60 s Cov80 (target 0.80)", "Daily 60 s Coverage (80% Interval) vs VSTOXX"),
        )
    ):
        _style_axis(ax)
        seen_lbls: set[str] = set()
        for di, (d_ts, sp_lbl) in enumerate(zip(tl_dates, tl_splits, strict=True)):
            if sp_lbl in split_shades:
                col_sh, lbl_sh = split_shades[sp_lbl]
                d_end = tl_dates[di + 1] if di + 1 < len(tl_dates) else d_ts + pd.Timedelta(days=1)
                ax.axvspan(d_ts, d_end, color=col_sh, alpha=0.55, label=lbl_sh if lbl_sh not in seen_lbls else None)
                seen_lbls.add(lbl_sh)
        ax.plot(tl_dates, series, color=GAN_COLOR, marker="o", linewidth=1.4, markersize=3.2, label="GAN (seed 42)", zorder=4)
        if ax_i == 1:
            ax.axhline(0.80, color=REAL_COLOR, linestyle="--", linewidth=1.1, label="Nominal 0.80")
        ax2 = ax.twinx()
        ax2.plot(tl_dates, tl_vx, color=APRIL_COLOR, alpha=0.65, linewidth=1.3, linestyle="--", label="Daily mean VSTOXX")
        ax2.set_ylabel("VSTOXX (vol pts)", color=APRIL_COLOR, fontsize=9)
        ax2.tick_params(axis="y", labelcolor=APRIL_COLOR)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title_p, fontsize=10)
        if ax_i == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.8, loc="upper left", ncol=3)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[1].set_xlabel("Trading day (2025)", fontsize=9)
    fig.suptitle("Group F1: Per-Day Error Timeline Across All 121 Trading Days (500 Starts/Day)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "f01_error_timeline")
    entries.append((p, "Group F: 121-day error timeline (daily 64 s Price KS & 60 s Cov80) shaded by split with VSTOXX overlay"))

    # F2. Error by stress decile: price KS, CRPS 60 s, Cov80 60 s binned by VSTOXX and rv_300 (GAN vs k-NN)
    k60 = int(round(60.0 / dt)) - 1
    # Pool June + April starts so the deciles span calm to crisis
    ctx_pool = np.concatenate([caches["test"][0]["b64_init_raw_ctx"], caches["stress"][0]["b64_init_raw_ctx"]], axis=0)
    r_blk_pool = np.concatenate([caches["test"][0]["b64_real_future"], caches["stress"][0]["b64_real_future"]], axis=0)
    r_cum60 = np.cumsum(r_blk_pool[:, :, TARGET_DM], axis=1)[:, k60]
    g_blk_pool = [
        np.concatenate([caches["test"][si]["b64_gen_path0"], caches["stress"][si]["b64_gen_path0"]], axis=0)
        for si in range(len(caches["test"]))
    ]
    g_cum60_seeds = [
        np.concatenate([caches["test"][si]["b64_gen_cum_dm"][:, :, k60], caches["stress"][si]["b64_gen_cum_dm"][:, :, k60]], axis=0)
        for si in range(len(caches["test"]))
    ]
    k_blk_pool = np.concatenate([knn_caches["test"]["b64_gen_path0"], knn_caches["stress"]["b64_gen_path0"]], axis=0)
    k_cum60 = np.concatenate([knn_caches["test"]["b64_gen_cum_dm"][:, :, k60], knn_caches["stress"]["b64_gen_cum_dm"][:, :, k60]], axis=0)

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
    stress_vars = (
        ("VSTOXX level (vol pts)", ctx_pool[:, _CTX_VX_LEVEL], ctx_pool[:, _CTX_VX_VALID] > 0.5),
        ("Trailing 5-min volatility rv_300 (ticks)", ctx_pool[:, _CTX_RV300], np.ones(len(ctx_pool), dtype=bool)),
    )
    for row, (s_lbl, s_val, s_ok) in enumerate(stress_vars):
        edges = np.quantile(s_val[s_ok], np.linspace(0.0, 1.0, 11))
        dec_x = []
        g_pks, g_crps, g_cov = [], [], []
        k_pks, k_crps, k_cov = [], [], []
        for di in range(10):
            hi_cmp = s_val <= edges[di + 1] if di == 9 else s_val < edges[di + 1]
            m = s_ok & (s_val >= edges[di]) & hi_cmp
            if m.sum() < 20:
                continue
            dec_x.append(float(s_val[m].mean()))
            # Price KS = mean KS over 1-step dm, 64s ret, spread (matches realism_table price_realism)
            gp_s = [evaluate_64s_blocks(r_blk_pool[m], gb[m])["realism_table"]["price_realism"]["ks"] for gb in g_blk_pool]
            g_pks.append(float(np.mean(gp_s)))
            k_pks.append(evaluate_64s_blocks(r_blk_pool[m], k_blk_pool[m])["realism_table"]["price_realism"]["ks"])
            g_crps.append(float(np.mean([crps_empirical(r_cum60[m], gc[m]) for gc in g_cum60_seeds])))
            k_crps.append(crps_empirical(r_cum60[m], k_cum60[m]))
            g_cov.append(float(np.mean([interval_coverage(r_cum60[m], gc[m], 0.80) for gc in g_cum60_seeds])))
            k_cov.append(interval_coverage(r_cum60[m], k_cum60[m], 0.80))

        for col, (gy, ky, mtitle, ylab) in enumerate(
            (
                (g_pks, k_pks, "64 s Price KS", "Price KS"),
                (g_crps, k_crps, "60 s CRPS", "CRPS (ticks)"),
                (g_cov, k_cov, "60 s Cov80", "Coverage (80%)"),
            )
        ):
            ax = axes[row, col]
            _style_axis(ax)
            ax.plot(dec_x, gy, color=GAN_COLOR, marker="o", linewidth=2.0, label="GAN (3-seed mean)")
            ax.plot(dec_x, ky, color=KNN_COLOR, marker="s", linewidth=1.8, label="k-NN (k=50)")
            if col == 2:
                ax.axhline(0.80, color=REAL_COLOR, linestyle="--", linewidth=1.0, label="Nominal 0.80")
            ax.set_xlabel(s_lbl, fontsize=9)
            if col == 0:
                ax.set_ylabel(ylab, fontsize=9)
            else:
                ax.set_ylabel(ylab, fontsize=8.5)
            ax.set_title(mtitle if row == 0 else f"{mtitle} vs rv_300", fontsize=9.8)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Group F2: Model Error by Market-Stress Decile (Pooled June + April Starts, GAN vs k-NN)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "f02_error_by_stress_decile")
    entries.append((p, "Group F: 64 s Price KS, 60 s CRPS, and 60 s Cov80 binned by VSTOXX and rv_300 deciles (GAN vs k-NN)"))

    # F3. Extrapolation map: where April's (and June's) spread, depth, and 64 s RV sit in the training ECDF
    tf = GANTransform.load(run_dirs[0] / "transform.json")
    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    train_arrs = [load_day_arrays(d, res, tf) for d in sp["train"]]
    pct_june = _compute_extrapolation_percentiles(train_arrs, caches["test"][0]["b64_real_future"], block_steps=w)
    pct_april = _compute_extrapolation_percentiles(train_arrs, caches["stress"][0]["b64_real_future"], block_steps=w)

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    _style_axis(ax)
    var_names = ["Spread", "Total Depth", "64 s RV"]
    positions_j = np.arange(len(var_names)) * 2.2 - 0.35
    positions_a = np.arange(len(var_names)) * 2.2 + 0.35
    vp_j = ax.violinplot([pct_june[v] for v in var_names], positions=positions_j, widths=0.58, showmedians=True, showextrema=False)
    vp_a = ax.violinplot([pct_april[v] for v in var_names], positions=positions_a, widths=0.58, showmedians=True, showextrema=False)
    for b in vp_j["bodies"]:
        b.set_facecolor(GAN_COLOR)
        b.set_alpha(0.55)
    vp_j["cmedians"].set_color(REAL_COLOR)
    for b in vp_a["bodies"]:
        b.set_facecolor(APRIL_COLOR)
        b.set_alpha(0.55)
    vp_a["cmedians"].set_color(REAL_COLOR)
    for vi, vname in enumerate(var_names):
        p_hi = 100.0 * float(np.mean(pct_april[vname] > 99.0))
        p_lo = 100.0 * float(np.mean(pct_april[vname] < 1.0))
        ax.text(positions_a[vi], 103.5, f"Apr >p99: {p_hi:.1f}%\n<p1: {p_lo:.1f}%", ha="center", va="bottom", fontsize=7.8, color=APRIL_COLOR)
        ax.text(positions_j[vi], 103.5, f"Jun med:\n{np.median(pct_june[vname]):.0f}%", ha="center", va="bottom", fontsize=7.8, color=GAN_COLOR)
    ax.axhline(99.0, color=APRIL_COLOR, linestyle="--", linewidth=1.1, label="Train 99th / 1st pct")
    ax.axhline(1.0, color=APRIL_COLOR, linestyle="--", linewidth=1.1)
    ax.axhline(50.0, color="#666666", linestyle=":", linewidth=0.9, label="Train median (50%)")
    ax.scatter([], [], color=GAN_COLOR, s=60, label="June test")
    ax.scatter([], [], color=APRIL_COLOR, s=60, label="April stress")
    ax.set_xticks(np.arange(len(var_names)) * 2.2)
    ax.set_xticklabels(var_names, fontsize=10)
    ax.set_ylim(-2.0, 118.0)
    ax.set_ylabel("Percentile within Split A training distribution (%)", fontsize=9.5)
    ax.set_title("Group F3: Extrapolation Map — June Test & April Stress Percentiles in Training Distribution", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    p, _ = _save_fig(fig, out_dir / "f03_extrapolation_map")
    entries.append((p, "Group F: Extrapolation map showing June and April spread, depth, and 64 s RV percentiles in training ECDF"))

    # F4. Reliability diagram: actual vs nominal central interval coverage (10%..90%) at 2, 10, 60 s
    levels = np.arange(0.10, 0.91, 0.10)
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6), sharex=True, sharey=True)
    for row, period in enumerate(("test", "stress")):
        r_cum = np.cumsum(caches[period][0]["b64_real_future"][:, :, TARGET_DM], axis=1)
        for col, hs in enumerate((2, 10, 60)):
            ax = axes[row, col]
            _style_axis(ax)
            k_i = int(round(hs / dt)) - 1
            y_t = r_cum[:, k_i]
            g_cov_mat = np.array(
                [[interval_coverage(y_t, c["b64_gen_cum_dm"][:, :, k_i], float(lv)) for lv in levels] for c in caches[period]]
            )
            k_cov_v = [interval_coverage(y_t, knn_caches[period]["b64_gen_cum_dm"][:, :, k_i], float(lv)) for lv in levels]
            ax.plot([0, 1], [0, 1], color=REAL_COLOR, linestyle="--", linewidth=1.1, label="Perfect calibration")
            ax.fill_between(levels, g_cov_mat.min(axis=0), g_cov_mat.max(axis=0), color=GAN_COLOR, alpha=0.22)
            ax.plot(levels, g_cov_mat.mean(axis=0), color=GAN_COLOR, marker="o", linewidth=2.0, label="GAN (3 seeds)")
            ax.plot(levels, k_cov_v, color=KNN_COLOR, marker="s", linewidth=1.6, linestyle=":", label="k-NN (k=50)")
            ax.set_xlim(0.05, 0.95)
            ax.set_ylim(0.05, 1.02)
            ax.set_title(f"{_period_label(period)} — {hs} s", fontsize=10)
            if row == 1:
                ax.set_xlabel("Nominal coverage", fontsize=9)
            if col == 0:
                ax.set_ylabel("Empirical coverage", fontsize=9)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group F4: Probabilistic Calibration Reliability Diagram (10%-90% Central Intervals)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "f04_reliability_diagram")
    entries.append((p, "Group F: Central-interval reliability diagram (10%-90% nominal vs actual coverage at 2, 10, 60 s)"))

    # F5. CRPS (and Cov80) against horizon (2, 4, 10, 20, 30, 60 s) for GAN, k-NN, VAR(1), Persistence
    fc_hs = (2, 4, 10, 20, 30, 60)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.2), sharex=True)
    for col, period in enumerate(("test", "stress")):
        r_blk = caches[period][0]["b64_real_future"]
        # Reconstruct dm-only 4-d tensor (M, K, W, 45) lightly for evaluate_probabilistic_forecast via cumsum directly
        r_cum = np.cumsum(r_blk[:, :, TARGET_DM], axis=1)
        gan_crps_s, gan_cov_s = [], []
        for c in caches[period]:
            g_crps, g_cov = [], []
            for hs in fc_hs:
                ki = int(round(hs / dt)) - 1
                g_crps.append(crps_empirical(r_cum[:, ki], c["b64_gen_cum_dm"][:, :, ki]))
                g_cov.append(interval_coverage(r_cum[:, ki], c["b64_gen_cum_dm"][:, :, ki], 0.80))
            gan_crps_s.append(g_crps)
            gan_cov_s.append(g_cov)
        knn_crps = [crps_empirical(r_cum[:, int(round(hs / dt)) - 1], knn_caches[period]["b64_gen_cum_dm"][:, :, int(round(hs / dt)) - 1]) for hs in fc_hs]
        knn_cov = [interval_coverage(r_cum[:, int(round(hs / dt)) - 1], knn_caches[period]["b64_gen_cum_dm"][:, :, int(round(hs / dt)) - 1], 0.80) for hs in fc_hs]

        # VAR(1) and Persistence from matched 500-start forecast cache using evaluate_probabilistic_forecast
        fc_r = knn_caches[period]["fc_real_future"]
        var_dm = knn_caches[period]["fc_var_paths_dm"]
        pers_dm = knn_caches[period]["fc_pers_paths_dm"]
        var_blk = np.zeros((*var_dm.shape, 45), dtype=np.float32)
        var_blk[..., TARGET_DM] = var_dm
        pers_blk = np.zeros((*pers_dm.shape, 45), dtype=np.float32)
        pers_blk[..., TARGET_DM] = pers_dm
        var_fc = evaluate_probabilistic_forecast(fc_r, var_blk, step_s=dt, horizons_s=fc_hs)
        pers_fc = evaluate_probabilistic_forecast(fc_r, pers_blk, step_s=dt, horizons_s=fc_hs)

        hx = np.array(fc_hs, dtype=np.float64)
        ax_c, ax_v = axes[0, col], axes[1, col]
        _style_axis(ax_c)
        _style_axis(ax_v)

        gc_mat = np.asarray(gan_crps_s)
        gv_mat = np.asarray(gan_cov_s)
        ax_c.fill_between(hx, gc_mat.min(axis=0), gc_mat.max(axis=0), color=GAN_COLOR, alpha=0.20)
        ax_c.plot(hx, gc_mat.mean(axis=0), color=GAN_COLOR, marker="o", linewidth=2.2, label="GAN (3 seeds)")
        ax_c.plot(hx, knn_crps, color=KNN_COLOR, marker="s", linewidth=1.8, label="k-NN (k=50)")
        ax_c.plot(hx, [var_fc[f"{h}s"]["crps"] for h in fc_hs], color=VAR_COLOR, marker="D", linewidth=1.6, label="Gaussian VAR(1)")
        ax_c.plot(hx, [pers_fc[f"{h}s"]["crps"] for h in fc_hs], color=PERSIST_COLOR, marker="^", linewidth=1.5, linestyle="--", label="Persistence")
        ax_c.set_title(f"{_period_label(period)}: CRPS vs Horizon", fontsize=10)
        if col == 0:
            ax_c.set_ylabel("CRPS (ticks, lower is better)", fontsize=9)
            ax_c.legend(frameon=False, fontsize=8, loc="upper left")

        ax_v.fill_between(hx, gv_mat.min(axis=0), gv_mat.max(axis=0), color=GAN_COLOR, alpha=0.20)
        ax_v.plot(hx, gv_mat.mean(axis=0), color=GAN_COLOR, marker="o", linewidth=2.2, label="GAN (3 seeds)")
        ax_v.plot(hx, knn_cov, color=KNN_COLOR, marker="s", linewidth=1.8, label="k-NN (k=50)")
        ax_v.plot(hx, [var_fc[f"{h}s"]["coverage_80"] for h in fc_hs], color=VAR_COLOR, marker="D", linewidth=1.6, label="Gaussian VAR(1)")
        ax_v.plot(hx, [pers_fc[f"{h}s"]["coverage_80"] for h in fc_hs], color=PERSIST_COLOR, marker="^", linewidth=1.5, linestyle="--", label="Persistence")
        ax_v.axhline(0.80, color=REAL_COLOR, linestyle="--", linewidth=1.0)
        ax_v.set_xticks(fc_hs)
        ax_v.set_xlabel("Forecast horizon (s)", fontsize=9)
        ax_v.set_title(f"{_period_label(period)}: 80% Coverage vs Horizon", fontsize=10)
        if col == 0:
            ax_v.set_ylabel("Empirical 80% coverage", fontsize=9)
    fig.suptitle("Group F5: Probabilistic Forecast CRPS and Coverage Across Horizons (2-60 s)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "f05_crps_vs_horizon")
    entries.append((p, "Group F: CRPS and 80% coverage across horizons 2, 4, 10, 20, 30, 60 s for GAN, k-NN, VAR(1), Persistence"))

    update_figures_index(fig_root / "INDEX.md", "Group F: Failure Analysis", entries)
    return entries


# ---------------------------------------------------------------------------
# Group G: Price Formation Ahead of Impact (`figures/g_price-formation/`)
# ---------------------------------------------------------------------------


def _compute_implicit_impact(blocks: np.ndarray, horizons_steps: tuple[int, ...]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Bucket ordinary rollout steps by own signed_vol and compute mean sign(Q)*(mid_{t+h}-mid_{t-1})."""
    # blocks: (M, W, 45); signed_vol at step k is sinh(blocks[:, k, _FLOW_SIGNED_VOL])
    # Mid change from before step k (t-1) to after step k+h is sum_{j=k..k+h} dm_j
    dm = blocks[:, :, TARGET_DM].astype(np.float64)
    sv = np.rint(np.sinh(blocks[:, :, _FLOW_SIGNED_VOL].astype(np.float64)))
    cum = np.concatenate([np.zeros((dm.shape[0], 1), dtype=np.float64), np.cumsum(dm, axis=1)], axis=1)
    max_h = max(horizons_steps)
    w_len = dm.shape[1]
    k_lim = w_len - max_h
    if k_lim <= 0:
        return {}
    sv_sub = sv[:, :k_lim]
    abs_sv = np.abs(sv_sub)
    sgn = np.sign(sv_sub)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bname, lo, hi in IMPLICIT_SIZE_BUCKETS:
        m = (abs_sv >= lo) if hi is None else ((abs_sv >= lo) & (abs_sv <= hi))
        if m.sum() < 20:
            continue
        means, ses = [], []
        for h in horizons_steps:
            # cum[:, k+h+1] - cum[:, k] = sum_{j=k..k+h} dm_j
            moves = (cum[:, h + 1 : k_lim + h + 1] - cum[:, :k_lim]) * sgn
            vals = moves[m]
            means.append(float(vals.mean()))
            ses.append(float(vals.std() / np.sqrt(len(vals))))
        out[bname] = (np.asarray(means), np.asarray(ses))
    return out


def plot_group_g(
    run_dirs: list[Path],
    *,
    fig_root: Path = DEFAULT_FIG_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str = "auto",
    res: str = DEFAULT_RES,
) -> list[tuple[Path, str]]:
    """Generate Group G (4 price-formation microstructure figures ahead of impact)."""
    out_dir = fig_root / "g_price-formation"
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = cfg.step_s(res)
    entries: list[tuple[Path, str]] = []

    caches: dict[str, list[dict[str, Any]]] = {}
    knn_caches: dict[str, dict[str, Any]] = {}
    for period in ("test", "stress"):
        caches[period], knn_caches[period] = _load_caches_for_period(run_dirs, period, cache_dir, device=device)

    # G1. Move probability P(dm > 0 | dm != 0) against level-1 book imbalance (10 buckets)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    imb_edges = np.linspace(-1.0, 1.0, 11)
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        prev_s = caches[period][0]["os_prev_state"].astype(np.float64)
        b1 = prev_s[:, STATE_BID_VOL.start]
        a1 = prev_s[:, STATE_ASK_VOL.start]
        imb = (b1 - a1) / np.maximum(b1 + a1, 1.0)

        def _up_curve(dm_arr: np.ndarray, imb_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xs_c, ys_c, ses_c = [], [], []
            for bi in range(10):
                hi_cmp = imb_arr <= imb_edges[bi + 1] if bi == 9 else imb_arr < imb_edges[bi + 1]
                m = (imb_arr >= imb_edges[bi]) & hi_cmp & (dm_arr != 0.0)
                if m.sum() >= 15:
                    p_up = float(np.mean(dm_arr[m] > 0.0))
                    xs_c.append(float(imb_arr[m].mean()))
                    ys_c.append(p_up)
                    ses_c.append(float(np.sqrt(p_up * (1.0 - p_up) / m.sum())))
            return np.asarray(xs_c), np.asarray(ys_c), np.asarray(ses_c)

        rx, ry, rse = _up_curve(caches[period][0]["os_real_next"][:, TARGET_DM], imb)
        g_dm_all = np.concatenate([c["os_gen_next"][:, TARGET_DM] for c in caches[period]])
        g_imb_all = np.tile(imb, len(caches[period]))
        gx, gy, gse = _up_curve(g_dm_all, g_imb_all)
        kx, ky, kse = _up_curve(knn_caches[period]["os_gen_next"][:, TARGET_DM], imb)

        ax.errorbar(rx, ry, yerr=rse, color=REAL_COLOR, marker="o", linewidth=2.0, capsize=3, label="Real")
        ax.errorbar(gx, gy, yerr=gse, color=GAN_COLOR, marker="s", linewidth=2.0, capsize=3, label="GAN (3 seeds)")
        ax.errorbar(kx, ky, yerr=kse, color=KNN_COLOR, marker="^", linewidth=1.6, linestyle="--", capsize=3, label="k-NN (k=50)")
        ax.axhline(0.5, color="#666666", linestyle=":", linewidth=0.9)
        ax.axvline(0.0, color="#666666", linestyle=":", linewidth=0.9)
        ax.set_xlabel("Level-1 imbalance (bid_1 - ask_1) / (bid_1 + ask_1) at t", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Conditional Up-Move Probability", fontsize=10)
        if col == 0:
            ax.set_ylabel("P(dm > 0 | dm != 0) at t+1", fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Group G1: Next-Step Price-Move Direction vs Level-1 Queue Imbalance", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "g01_move_prob_vs_imbalance")
    entries.append((p, "Group G: P(dm > 0 | dm != 0) against level-1 queue imbalance, Real vs GAN vs k-NN (June & April)"))

    # G2. Implicit impact curve from ordinary 64 s rollouts (no injection)
    # Horizons up to 15 steps (30 s) inside 32-step blocks so every event has full post-window; also show up to 20 steps (40 s)
    imp_h_steps = (0, 1, 3, 5, 10, 15, 20)
    imp_h_s = np.array([h * dt for h in imp_h_steps])
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), sharex=True, sharey="row")
    cmap = plt.get_cmap("viridis")
    for row, period in enumerate(("test", "stress")):
        r_imp = _compute_implicit_impact(caches[period][0]["b64_real_future"], imp_h_steps)
        g_blk_all = np.concatenate([c["b64_gen_path0"] for c in caches[period]], axis=0)
        g_imp = _compute_implicit_impact(g_blk_all, imp_h_steps)
        buckets_show = [b for b, _, _ in IMPLICIT_SIZE_BUCKETS if b in r_imp and b in g_imp]
        for col, (imp_dict, kind) in enumerate(((r_imp, "Real 64 s blocks"), (g_imp, "GAN 64 s rollouts (3 seeds)"))):
            ax = axes[row, col]
            _style_axis(ax)
            for bi, bname in enumerate(buckets_show):
                mu, se = imp_dict[bname]
                cc = cmap(bi / max(len(buckets_show) - 1, 1))
                ax.plot(imp_h_s, mu, color=cc, marker="o", linewidth=1.7, markersize=3.8, label=bname)
                ax.fill_between(imp_h_s, mu - 1.96 * se, mu + 1.96 * se, color=cc, alpha=0.12)
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            ax.set_title(f"{_period_label(period)} — {kind}", fontsize=10)
            if row == 1:
                ax.set_xlabel("Horizon after signed-volume step (s)", fontsize=9)
            if col == 0:
                ax.set_ylabel("Mean sign(Q) * (mid_{t+h} - mid_{t-1}) (ticks)", fontsize=8.8)
            if row == 0 and col == 1:
                ax.legend(title="|signed_vol| (lots)", frameon=False, fontsize=7.5, title_fontsize=8, ncol=2, loc="upper left")
    fig.suptitle("Group G2: Implicit Market Impact Inside Unperturbed 64 s Rollouts (Real vs GAN)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "g02_implicit_impact_curve")
    entries.append((p, "Group G: Implicit impact curves by own signed_vol bucket in ordinary 64 s rollouts (Real vs GAN, June & April)"))

    # G3. Move size against level-1 queue tercile and spread state (P(dm != 0) and mean |dm|)
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2))
    for row, period in enumerate(("test", "stress")):
        prev_s = caches[period][0]["os_prev_state"].astype(np.float64)
        q1_tot = prev_s[:, STATE_ASK_VOL.start] + prev_s[:, STATE_BID_VOL.start]
        sp_prev = np.rint(prev_s[:, STATE_SPREAD])
        q_edges = np.quantile(q1_tot, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        q_masks = [
            q1_tot <= q_edges[1],
            (q1_tot > q_edges[1]) & (q1_tot <= q_edges[2]),
            q1_tot > q_edges[2],
        ]
        sp_masks = [sp_prev == 1, sp_prev == 2, sp_prev >= 3]

        dm_r = caches[period][0]["os_real_next"][:, TARGET_DM]
        dm_g_seeds = [c["os_gen_next"][:, TARGET_DM] for c in caches[period]]
        dm_k = knn_caches[period]["os_gen_next"][:, TARGET_DM]

        panel_specs = (
            (q_masks, ["Shallow", "Medium", "Deep"], lambda d: float(np.mean(d != 0.0)), "P(dm != 0) by L1 Queue", "P(dm != 0)"),
            (q_masks, ["Shallow", "Medium", "Deep"], lambda d: float(np.mean(np.abs(d))), "Mean |dm| by L1 Queue", "Mean |dm| (ticks)"),
            (sp_masks, ["1 tick", "2 ticks", "3+ ticks"], lambda d: float(np.mean(d != 0.0)), "P(dm != 0) by Spread", "P(dm != 0)"),
            (sp_masks, ["1 tick", "2 ticks", "3+ ticks"], lambda d: float(np.mean(np.abs(d))), "Mean |dm| by Spread", "Mean |dm| (ticks)"),
        )
        xs = np.arange(3)
        for col, (masks, xlbls, stat_fn, title_p, ylab) in enumerate(panel_specs):
            ax = axes[row, col]
            _style_axis(ax)
            rv = [stat_fn(dm_r[m]) if m.any() else np.nan for m in masks]
            gv = [float(np.mean([stat_fn(dg[m]) for dg in dm_g_seeds])) if m.any() else np.nan for m in masks]
            kv = [stat_fn(dm_k[m]) if m.any() else np.nan for m in masks]
            ax.bar(xs - 0.25, rv, width=0.25, color=REAL_COLOR, label="Real")
            ax.bar(xs, gv, width=0.25, color=GAN_COLOR, label="GAN (3 seeds)")
            ax.bar(xs + 0.25, kv, width=0.25, color=KNN_COLOR, label="k-NN")
            ax.set_xticks(xs)
            ax.set_xticklabels(xlbls, fontsize=8.5)
            ax.set_title(f"{_period_label(period)}: {title_p}", fontsize=9.2)
            ax.set_ylabel(ylab, fontsize=8.5)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Group G3: Next-Step Move Probability and Magnitude vs L1 Queue Size and Spread State", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p, _ = _save_fig(fig, out_dir / "g03_move_size_vs_queue_and_spread")
    entries.append((p, "Group G: P(dm != 0) and mean |dm| by L1 queue tercile and spread state (Real vs GAN vs k-NN, June & April)"))

    # G4. Conditional spread: GAN cond_dv_var vs k-NN conditional variance across all 20 levels (mode-collapse check)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    lvl_labels = [f"A{k}" for k in range(1, L + 1)] + [f"B{k}" for k in range(1, L + 1)]
    for col, period in enumerate(("test", "stress")):
        ax = axes[col]
        _style_axis(ax)
        v_knn = knn_caches[period]["cond_dv_var_knn"].astype(np.float64)
        v_gan_seeds = np.asarray([c["cond_dv_var"].astype(np.float64) for c in caches[period]])
        v_gan = v_gan_seeds.mean(axis=0)

        # Plot std = sqrt(var) in lots for intuitive units, with ratio annotated
        s_knn = np.sqrt(np.maximum(v_knn, 0.0))
        s_gan = np.sqrt(np.maximum(v_gan, 0.0))
        lim_hi = max(float(s_knn.max()), float(s_gan.max())) * 1.12
        ax.plot([0, lim_hi], [0, lim_hi], color=REAL_COLOR, linestyle="--", linewidth=1.1, label="45 deg (GAN = k-NN)")
        ax.scatter(s_knn[:L], s_gan[:L], color=GAN_COLOR, marker="o", s=55, label="Ask L1-L10", zorder=4)
        ax.scatter(s_knn[L:], s_gan[L:], color=APRIL_COLOR, marker="D", s=50, label="Bid L1-L10", zorder=4)
        for i in (0, 1, 4, 9, L, L + 1, L + 4, L + 9):
            ax.annotate(lvl_labels[i], (s_knn[i], s_gan[i]), textcoords="offset points", xytext=(4, 3), fontsize=7.8)
        ratio = float(np.mean(s_gan / np.maximum(s_knn, 1e-12)))
        ax.text(
            0.04,
            0.94,
            f"Mean conditional std ratio (GAN/k-NN) = {ratio:.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )
        ax.set_xlim(0, lim_hi)
        ax.set_ylim(0, lim_hi)
        ax.set_xlabel("k-NN conditional std of dv_l across 50 neighbours (lots)", fontsize=9)
        ax.set_ylabel("GAN conditional std of dv_l across 64 draws (lots)", fontsize=9)
        ax.set_title(f"{_period_label(period)}: Conditional Volume-Change Spread", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Group G4: Mode-Collapse Check — Conditional Spread of Volume Changes (GAN vs k-NN)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p, _ = _save_fig(fig, out_dir / "g04_conditional_spread")
    entries.append((p, "Group G: Conditional std of per-level volume changes (GAN 64 draws vs k-NN 50 neighbours, June & April)"))

    update_figures_index(fig_root / "INDEX.md", "Group G: Price Formation", entries)
    return entries


# ---------------------------------------------------------------------------
# Task-linked groups H-L CLI hooks
# ---------------------------------------------------------------------------


def run_task1_plots(fig_root: Path = DEFAULT_FIG_ROOT, report_dir: Path = DEFAULT_REPORT_DIR) -> None:
    """Group H: trade-direction figures from Task 1 output if present."""
    ts_path = report_dir / "trade_sign_agreement.json"
    if not ts_path.is_file():
        print(f"[task1] {ts_path} not found; run common/check_trade_sign.py against pipeline tick features first.")
        return
    out_dir = fig_root / "h_task1"
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = _plot_trade_direction_b2(json.loads(ts_path.read_text()), out_dir, id_prefix="h", start_idx=1)
    if entries:
        update_figures_index(fig_root / "INDEX.md", "Group H: Trade Direction (Task 1)", entries)
        print(f"[task1] wrote {len(entries)} figure(s) -> {out_dir}")


def run_task2_plots(fig_root: Path = DEFAULT_FIG_ROOT, report_dir: Path = DEFAULT_REPORT_DIR) -> None:
    """Group I: regenerate classifier figures from reports/discriminator_test.json via discriminator_test."""
    disc_json = report_dir / "discriminator_test.json"
    if not disc_json.is_file():
        print(f"[task2] {disc_json} not found; run `uv run python -m lobgen.lobgan.discriminator_test` first.")
        return
    from lobgen.lobgan import discriminator_test as dt_mod

    payload = json.loads(disc_json.read_text())
    entries = dt_mod.generate_all_figures(payload, fig_root / "i_task2")
    update_figures_index(fig_root / "INDEX.md", "Group I: Real-vs-Fake Classifier Test (Task 2)", entries)
    print(f"[task2] regenerated {len(entries)} Group I figures -> {fig_root / 'i_task2'}")


def run_task3_plots(fig_root: Path = DEFAULT_FIG_ROOT, impact_dir: Path = DEFAULT_IMPACT_DIR) -> None:
    """Group J: regenerate market-impact figures via impact_report."""
    if not (impact_dir / "empirical_test.json").is_file():
        print(f"[task3] empirical impact files not found in {impact_dir}; run Task 3 scripts first.")
        return
    from lobgen.lobgan import impact_report as ir_mod

    ir_mod.run_impact_report(impact_dir=impact_dir, fig_dir=fig_root / "j_task3")
    print(f"[task3] regenerated Group J figures -> {fig_root / 'j_task3'}")


def run_task4_plots(runs_dir: Path = DEFAULT_RUNS_DIR) -> None:
    """Group K: GAN-R regime-control figures (requires Task 4 GAN-R checkpoints)."""
    ganr_runs = sorted(runs_dir.glob("*ganr*"))
    if not ganr_runs:
        print(f"[task4] no GAN-R runs found in {runs_dir}; train Task 4 (GAN-R) before generating Group K figures.")
        return
    print(f"[task4] found {len(ganr_runs)} GAN-R run(s); run ganr_tests.py to produce Group K inputs.")


def run_combined_plots(runs_dir: Path = DEFAULT_RUNS_DIR, impact_dir: Path = DEFAULT_IMPACT_DIR) -> None:
    """Group L: cross-task figures combining market impact (Task 3) and GAN-R (Task 4)."""
    ganr_runs = sorted(runs_dir.glob("*ganr*"))
    has_impact = (impact_dir / "empirical_test.json").is_file()
    if not ganr_runs or not has_impact:
        print(
            "[combined] Group L requires both Task 3 impact outputs and Task 4 GAN-R runs "
            f"(impact_ready={has_impact}, ganr_runs={len(ganr_runs)})."
        )
        return
    print("[combined] prerequisites detected; generate regime-conditioned impact outputs via Task 4 step 11.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate LOB GAN result figures by group and update figures/INDEX.md.")
    sub = p.add_subparsers(dest="group", required=True)

    def _add_common(sp: argparse.ArgumentParser, *, needs_model: bool = True) -> None:
        sp.add_argument("--fig-root", type=Path, default=DEFAULT_FIG_ROOT)
        sp.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
        sp.add_argument("--json-dir", type=Path, default=DEFAULT_JSON_DIR)
        sp.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
        sp.add_argument("--impact-dir", type=Path, default=DEFAULT_IMPACT_DIR)
        if needs_model:
            sp.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
            sp.add_argument("--config-name", type=str, default=MAIN_CONFIG_2S)
            sp.add_argument("--device", type=str, default="auto")

    sp_cache = sub.add_parser("cache", help="Build reusable rollout and one-step caches in figures/cache/")
    _add_common(sp_cache, needs_model=True)
    sp_cache.add_argument("--force", action="store_true")
    sp_cache.add_argument("--skip-timeline", action="store_true")

    for name, needs_m, hlp in (
        ("gen-vs-real", True, "Group A: Generated vs real diagnostics"),
        ("direction", True, "Group B: Price direction (B1) and trade direction (B2)"),
        ("report", False, "Group C: Report-number summary figures (no model needed)"),
        ("real", False, "Group D: Real-data-only reference curves (no model needed)"),
        ("drift", True, "Group E: 1-hour drift diagnosis and frozen-RV feedback test"),
        ("failure", True, "Group F: Failure modes by day, stress decile, extrapolation, horizon"),
        ("price-formation", True, "Group G: Microstructure price-formation checks"),
        ("all", True, "Build caches (if missing) and generate all Groups A-G"),
    ):
        sp_g = sub.add_parser(name, help=hlp)
        _add_common(sp_g, needs_model=needs_m)
        if name == "report":
            sp_g.add_argument("--florian-data", type=Path, default=None)

    for name, hlp in (
        ("task1", "Group H: Trade-direction agreement figures (Task 1)"),
        ("task2", "Group I: Real-vs-fake classifier figures (Task 2)"),
        ("task3", "Group J: Market-impact figures (Task 3)"),
        ("task4", "Group K: GAN-R regime-control figures (Task 4)"),
        ("combined", "Group L: Cross-task figures (Tasks 3 + 4)"),
    ):
        sp_t = sub.add_parser(name, help=hlp)
        _add_common(sp_t, needs_model=True)

    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    grp = args.group

    if grp == "report":
        entries = plot_group_c(
            fig_root=args.fig_root,
            json_dir=args.json_dir,
            report_dir=args.report_dir,
            florian_data_path=args.florian_data,
        )
        print(f"[report] wrote {len(entries)} Group C figures -> {args.fig_root / 'c_report'}")
        return

    if grp == "real":
        entries = plot_group_d(
            fig_root=args.fig_root,
            cache_dir=args.cache_dir,
            impact_dir=args.impact_dir,
        )
        print(f"[real] wrote {len(entries)} Group D figures -> {args.fig_root / 'd_real'}")
        return

    if grp == "task1":
        run_task1_plots(fig_root=args.fig_root, report_dir=args.report_dir)
        return
    if grp == "task2":
        run_task2_plots(fig_root=args.fig_root, report_dir=args.report_dir)
        return
    if grp == "task3":
        run_task3_plots(fig_root=args.fig_root, impact_dir=args.impact_dir)
        return
    if grp == "task4":
        run_task4_plots(runs_dir=args.runs_dir)
        return
    if grp == "combined":
        run_combined_plots(runs_dir=args.runs_dir, impact_dir=args.impact_dir)
        return

    run_dirs = discover_main_runs(args.runs_dir, config_name=args.config_name, split=DEFAULT_SPLIT)
    if not run_dirs:
        raise SystemExit(f"no trained checkpoints for {args.config_name} (Split {DEFAULT_SPLIT}) found in {args.runs_dir}")
    print(f"[plot_results] using {len(run_dirs)} run(s): {[p.name for p in run_dirs]}")

    if grp == "cache":
        tf = GANTransform.load(run_dirs[0] / "transform.json")
        days = cfg.available_days()
        sp = cfg.split_days(DEFAULT_SPLIT, days)
        for period in ("test", "stress"):
            compute_real_reference_facts(
                sp[period],
                res=DEFAULT_RES,
                cache_path=args.cache_dir / f"real_ref_split{DEFAULT_SPLIT}_{DEFAULT_RES}_{period}.json",
                force=args.force,
            )
            for rd in run_dirs:
                build_model_cache(rd, period, cache_dir=args.cache_dir, device=args.device, force=args.force)
            build_knn_cache(tf, period, cache_dir=args.cache_dir, force=args.force)
        if not args.skip_timeline:
            build_daily_timeline_cache(run_dirs[0], cache_dir=args.cache_dir, device=args.device, force=args.force)
        return

    if grp in ("gen-vs-real", "all"):
        entries = plot_group_a(
            run_dirs, fig_root=args.fig_root, cache_dir=args.cache_dir, json_dir=args.json_dir, device=args.device
        )
        print(f"[gen-vs-real] wrote {len(entries)} Group A figures -> {args.fig_root / 'a_gen-vs-real'}")

    if grp in ("direction", "all"):
        entries = plot_group_b(
            run_dirs, fig_root=args.fig_root, cache_dir=args.cache_dir, report_dir=args.report_dir, device=args.device
        )
        print(f"[direction] wrote {len(entries)} Group B figures -> {args.fig_root / 'b_direction'}")

    if grp == "all":
        entries_c = plot_group_c(fig_root=args.fig_root, json_dir=args.json_dir, report_dir=args.report_dir)
        print(f"[report] wrote {len(entries_c)} Group C figures -> {args.fig_root / 'c_report'}")
        entries_d = plot_group_d(fig_root=args.fig_root, cache_dir=args.cache_dir, impact_dir=args.impact_dir)
        print(f"[real] wrote {len(entries_d)} Group D figures -> {args.fig_root / 'd_real'}")

    if grp in ("drift", "all"):
        entries = plot_group_e(
            run_dirs,
            fig_root=args.fig_root,
            cache_dir=args.cache_dir,
            json_dir=args.json_dir,
            report_dir=args.report_dir,
            device=args.device,
        )
        print(f"[drift] wrote {len(entries)} Group E figures -> {args.fig_root / 'e_drift'}")

    if grp in ("failure", "all"):
        entries = plot_group_f(
            run_dirs, fig_root=args.fig_root, cache_dir=args.cache_dir, device=args.device
        )
        print(f"[failure] wrote {len(entries)} Group F figures -> {args.fig_root / 'f_failure'}")

    if grp in ("price-formation", "all"):
        entries = plot_group_g(
            run_dirs, fig_root=args.fig_root, cache_dir=args.cache_dir, device=args.device
        )
        print(f"[price-formation] wrote {len(entries)} Group G figures -> {args.fig_root / 'g_price-formation'}")


if __name__ == "__main__":
    main()
