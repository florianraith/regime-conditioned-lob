"""Full evaluation suite for trained LOB GAN checkpoints (EMA weights).

Evaluates a finished run directory (`best.pt` or a specified checkpoint) on:
  1. Validation checkpoint score (identical sampling protocol to `baselines.py`)
  2. Test one-step conditional realism (marginals, dv correlation, P(dm = 0), spread shares,
     conditional PIT calibration, conditional dv variance) and book validity
  3. Test 64 s block rollout realism (price/volume KS, W1, KL, JS table with bootstrap 95% CIs,
     |r| ACF, four block regimes, imbalance ACF, OFI-return correlation, path shape)
  4. Probabilistic forecasting (CRPS & 80% coverage at 2, 10, 60 s)
  5. Long-horizon stability & stylized facts across 64 s, 5 min, 30 min, and 1 h rollouts
     (final-block degradation, depth/spread drift ratios, blow-up/collapse counts, return tails,
     return & |r| ACF, signature plot, depth profile, intraday seasonality)
  6. Out-of-sample stress test (April tariff shock on Split A) vs Test (June), including
     extrapolation percentiles within the training range and VSTOXX relationship
  7. Side-by-side Baselines vs LOB GAN comparison table in JSON and Markdown.

CLI:
  uv run python -m lobgen.lobgan.evaluate --run-dir ../data/generative/sample6m/lobgan/runs/<run_id>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import kurtosis, spearmanr

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS
from lobgen.common.metrics import (
    abs_return_autocorr,
    all_distances,
    bootstrap_ci,
    compute_block_regimes,
    compute_checkpoint_score,
    conditional_pit_ks,
    evaluate_64s_blocks,
    evaluate_one_step,
    evaluate_probabilistic_forecast,
    fit_train_quantile_bins,
    ks_distance,
    w1_distance,
)
from lobgen.common.transforms import (
    GANTransform,
    L,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_VOL,
    project_target,
)
from lobgen.lobgan.baselines import sample_fixed_pairs
from lobgen.lobgan.dataset import DayArrays, load_day_arrays
from lobgen.lobgan.model import GeneratorEMA, LOBGAN, ModelConfig, make_gan_step_sampler
from lobgen.lobgan.report_extras import build_realism_markdown
from lobgen.lobgan.simulate import RolloutResult, RolloutStarts, run_rollouts, sample_rollout_starts
from lobgen.lobgan.train import select_device

# Flow indices inside 45-d target: [log1p(n_upd), log1p(n_trd), asinh(signed_vol), asinh(ofi_1), asinh(ofi_10)]
_FLOW_OFI_1 = TARGET_FLOW.start + 3
_FLOW_OFI_10 = TARGET_FLOW.start + 4

# Context indices inside 8-d raw_ctx: [rv_300, rv_600, sin_tod, cos_tod, dst, vx_level, vx_chg_300, vx_valid]
_CTX_VX_LEVEL = 5
_CTX_VX_VALID = 7

# Standard evaluation horizons (name -> duration in seconds)
LONG_HORIZONS_S: tuple[tuple[str, int], ...] = (
    ("64s", 64),
    ("5min", 300),
    ("30min", 1800),
    ("1h", 3600),
)

# Default repo-tracked directory for Markdown evaluation reports
DEFAULT_REPORT_DIR = cfg.REPO_ROOT / "reports"


def load_ema_checkpoint(
    run_dir: Path,
    *,
    checkpoint_name: str = "best.pt",
    device: str = "auto",
) -> tuple[GeneratorEMA, GANTransform, dict[str, Any], torch.device]:
    """Load EMA generator, train-fitted transform, and checkpoint metadata from `run_dir`."""
    run_dir = Path(run_dir)
    ckpt_path = run_dir / checkpoint_name
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    tf_path = run_dir / "transform.json"
    if not tf_path.is_file():
        raise FileNotFoundError(f"transform not found: {tf_path}")

    dev = select_device(device)
    tf = GANTransform.load(tf_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_cfg = ckpt["config"]
    mcfg = ModelConfig.from_dict(train_cfg["model"])
    model = LOBGAN(mcfg, dm_mean=tf.dm_mean, dm_std=tf.dm_std)
    ema = GeneratorEMA(model, decay=float(train_cfg.get("ema_decay", 0.999)))
    ema.load_state_dict(ckpt["ema"])
    ema.to(dev)
    ema.generator.eval()
    if ema.history_encoder is not None:
        ema.history_encoder.eval()

    meta = {
        "run_dir": str(run_dir),
        "config_name": train_cfg.get("config_name"),
        "checkpoint": checkpoint_name,
        "step": int(ckpt["step"]),
        "best_step": int(ckpt.get("best_step", ckpt["step"])),
        "best_score": float(ckpt.get("best_score", float("nan"))),
        "split": str(train_cfg.get("split", tf.split)),
        "res": str(train_cfg.get("res", tf.res)),
        "seed": int(train_cfg.get("seed", 0)),
        "model_config": mcfg.to_dict(),
        "parameter_counts": model.parameter_counts(),
    }
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        meta["train_summary"] = {
            "completed_steps": summary.get("completed_steps"),
            "total_wall_s": summary.get("total_wall_s"),
            "avg_gen_steps_per_s": summary.get("avg_gen_steps_per_s"),
            "train_device": summary.get("device"),
        }
    return ema, tf, meta, dev


def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    val = float(np.corrcoef(x, y)[0, 1])
    return val if np.isfinite(val) else 0.0


def _pooled_autocorr(series: np.ndarray, lags: tuple[int, ...] | list[int]) -> dict[int, float]:
    """Pooled autocorrelation across trajectories of shape (N, T) at requested lags."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    t_len = arr.shape[1]
    out: dict[int, float] = {}
    for lag in lags:
        if lag < 1 or lag >= t_len - 1:
            continue
        out[int(lag)] = _safe_corrcoef(arr[:, :-lag], arr[:, lag:])
    return out


def _max_drawdowns(dm_blocks: np.ndarray) -> np.ndarray:
    """Maximum peak-to-trough drawdown (in ticks, >= 0) of cumulative mid path per block (N, T)."""
    cum = np.concatenate(
        [np.zeros((dm_blocks.shape[0], 1), dtype=np.float64), np.cumsum(dm_blocks, axis=1)],
        axis=1,
    )
    running_max = np.maximum.accumulate(cum, axis=1)
    return np.max(running_max - cum, axis=1)


def _mean_signed_run_lengths(dm_blocks: np.ndarray) -> dict[str, float]:
    """Mean consecutive run length of positive (up) and negative (down) mid moves."""
    signs = np.sign(np.asarray(dm_blocks, dtype=np.float64))
    up_runs: list[int] = []
    dn_runs: list[int] = []
    for row in signs:
        cur_s = 0.0
        cur_len = 0
        for s in row:
            if s != 0.0 and s == cur_s:
                cur_len += 1
            else:
                if cur_len > 0:
                    (up_runs if cur_s > 0 else dn_runs).append(cur_len)
                cur_s = float(s)
                cur_len = 1 if s != 0.0 else 0
        if cur_len > 0:
            (up_runs if cur_s > 0 else dn_runs).append(cur_len)
    return {
        "mean_up_run": float(np.mean(up_runs)) if up_runs else 0.0,
        "mean_down_run": float(np.mean(dn_runs)) if dn_runs else 0.0,
        "n_up_runs": len(up_runs),
        "n_down_runs": len(dn_runs),
    }


def evaluate_microstructure_and_path_shape(
    real_blocks: np.ndarray,
    gen_blocks: np.ndarray,
) -> dict[str, Any]:
    """Evaluate imbalance ACF, OFI-return cross-correlation, max drawdown, and move run lengths."""
    rb = np.asarray(real_blocks, dtype=np.float64)
    gb = np.asarray(gen_blocks, dtype=np.float64)
    if gb.ndim == 4:
        gb = gb.reshape(-1, gb.shape[-2], gb.shape[-1])

    r_reg = compute_block_regimes(rb)
    g_reg = compute_block_regimes(gb)

    lags = (1, 2, 3, 4, 5)
    r_imb_acf = _pooled_autocorr(r_reg["imbalance"], lags)
    g_imb_acf = _pooled_autocorr(g_reg["imbalance"], lags)
    imb_mae = (
        float(np.mean([abs(r_imb_acf[k] - g_imb_acf[k]) for k in r_imb_acf])) if r_imb_acf else 0.0
    )

    r_dm = rb[:, :, TARGET_DM]
    g_dm = gb[:, :, TARGET_DM]
    r_ofi1 = np.sinh(rb[:, :, _FLOW_OFI_1])
    g_ofi1 = np.sinh(gb[:, :, _FLOW_OFI_1])
    r_ofi10 = np.sinh(rb[:, :, _FLOW_OFI_10])
    g_ofi10 = np.sinh(gb[:, :, _FLOW_OFI_10])

    ofi_corr = {
        "ofi1_dm_lag0_real": _safe_corrcoef(r_ofi1, r_dm),
        "ofi1_dm_lag0_gen": _safe_corrcoef(g_ofi1, g_dm),
        "ofi10_dm_lag0_real": _safe_corrcoef(r_ofi10, r_dm),
        "ofi10_dm_lag0_gen": _safe_corrcoef(g_ofi10, g_dm),
        "ofi1_dm_lead1_real": _safe_corrcoef(r_ofi1[:, :-1], r_dm[:, 1:]),
        "ofi1_dm_lead1_gen": _safe_corrcoef(g_ofi1[:, :-1], g_dm[:, 1:]),
    }

    r_mdd = _max_drawdowns(r_dm)
    g_mdd = _max_drawdowns(g_dm)
    return {
        "imbalance_acf": {
            "lags": list(r_imb_acf.keys()),
            "real": [r_imb_acf[k] for k in r_imb_acf],
            "gen": [g_imb_acf[k] for k in r_imb_acf],
            "mae": imb_mae,
        },
        "ofi_return_corr": ofi_corr,
        "max_drawdown": {
            "real_mean": float(r_mdd.mean()),
            "gen_mean": float(g_mdd.mean()),
            "real_p90": float(np.quantile(r_mdd, 0.90)),
            "gen_p90": float(np.quantile(g_mdd, 0.90)),
            "ks": ks_distance(r_mdd, g_mdd),
            "w1": w1_distance(r_mdd, g_mdd),
        },
        "run_lengths": {
            "real": _mean_signed_run_lengths(r_dm),
            "gen": _mean_signed_run_lengths(g_dm),
        },
    }


def compute_block_bootstrap_cis(
    real_blocks: np.ndarray,
    gen_blocks: np.ndarray,
    *,
    train_bins: dict[str, np.ndarray] | None = None,
    n_boot: int = 100,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Bootstrap 95% confidence intervals over contexts for headline 64 s block KS/W1 metrics."""
    rb = np.asarray(real_blocks, dtype=np.float64)
    gb = np.asarray(gen_blocks, dtype=np.float64)
    if gb.ndim == 3:
        gb = gb[:, None, :, :]
    n_ctx = rb.shape[0]
    if gb.shape[0] != n_ctx or n_ctx < 2 or n_boot <= 0:
        return {}

    r_ret = rb[:, :, TARGET_DM].sum(axis=1)
    g_ret = gb[:, :, :, TARGET_DM].sum(axis=2)  # (N_ctx, K)
    r_sp = rb[:, :, TARGET_SPREAD]  # (N_ctx, W)
    g_sp = gb[:, :, :, TARGET_SPREAD]  # (N_ctx, K, W)
    r_v1 = rb[:, :, TARGET_ASK_VOL.start]  # (N_ctx, W)
    g_v1 = gb[:, :, :, TARGET_ASK_VOL.start]  # (N_ctx, K, W)

    # Pre-flatten per-context values for fast resampling inside the bootstrap loop
    specs = {
        "ret_64s_ks": lambda idx: ks_distance(r_ret[idx], g_ret[idx]),
        "ret_64s_w1": lambda idx: w1_distance(r_ret[idx], g_ret[idx]),
        "spread_ks": lambda idx: ks_distance(r_sp[idx], g_sp[idx]),
        "ask_vol_1_ks": lambda idx: ks_distance(r_v1[idx], g_v1[idx]),
    }

    out: dict[str, dict[str, float]] = {}
    for i, (name, fn) in enumerate(specs.items()):
        pt, lo, hi = bootstrap_ci(n_ctx, fn, n_boot=n_boot, alpha=0.05, seed=seed + i)
        out[name] = {"point": pt, "ci95_lo": lo, "ci95_hi": hi}

    # Headline price_realism and volume_realism KS/W1 intervals via context resampling
    if train_bins is not None and n_boot > 0:
        rng = np.random.default_rng(seed + 100)
        n_tbl_boot = min(n_boot, 40)
        pr_ks = np.empty(n_tbl_boot, dtype=np.float64)
        pr_w1 = np.empty(n_tbl_boot, dtype=np.float64)
        vr_ks = np.empty(n_tbl_boot, dtype=np.float64)
        vr_w1 = np.empty(n_tbl_boot, dtype=np.float64)
        for bi in range(n_tbl_boot):
            idx = rng.integers(0, n_ctx, size=n_ctx)
            res_b = evaluate_64s_blocks(rb[idx], gb[idx], train_bins=train_bins)
            rt = res_b["realism_table"]
            pr_ks[bi] = rt["price_realism"]["ks"]
            pr_w1[bi] = rt["price_realism"]["w1"]
            vr_ks[bi] = rt["volume_realism"]["ks"]
            vr_w1[bi] = rt["volume_realism"]["w1"]
        full_rt = evaluate_64s_blocks(rb, gb, train_bins=train_bins)["realism_table"]
        for key, pt, draws in (
            ("price_realism_ks", full_rt["price_realism"]["ks"], pr_ks),
            ("price_realism_w1", full_rt["price_realism"]["w1"], pr_w1),
            ("volume_realism_ks", full_rt["volume_realism"]["ks"], vr_ks),
            ("volume_realism_w1", full_rt["volume_realism"]["w1"], vr_w1),
        ):
            out[key] = {
                "point": float(pt),
                "ci95_lo": float(np.quantile(draws, 0.025)),
                "ci95_hi": float(np.quantile(draws, 0.975)),
            }
    return out


def evaluate_conditional_calibration(
    step_fn,
    pairs: dict[str, np.ndarray],
    *,
    n_contexts: int = 500,
    n_samples: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate one-step conditional PIT calibration and conditional dv variance across `n_samples` draws."""
    n_c = min(n_contexts, len(pairs["state_norm"]))
    s_rep = np.repeat(pairs["state_norm"][:n_c], n_samples, axis=0)
    f_rep = np.repeat(pairs["flow_norm"][:n_c], n_samples, axis=0)
    h_rep = np.repeat(pairs["hist_norm"][:n_c], n_samples, axis=0)
    c_rep = np.repeat(pairs["ctx_norm"][:n_c], n_samples, axis=0)
    pm_rep = np.repeat(pairs["prev_mid"][:n_c], n_samples, axis=0)

    rng = np.random.default_rng(seed)
    raw = step_fn(s_rep, f_rep, h_rep, c_rep, rng)
    proj, _, _ = project_target(raw, prev_mid=pm_rep)
    proj_3d = proj.reshape(n_c, n_samples, -1)

    prev_vol = pairs["prev_raw_state"][:n_c, 19:39]  # (n_c, 20)
    real_next = pairs["real_next_raw"][:n_c]

    gen_dm = proj_3d[:, :, TARGET_DM]
    real_dm = real_next[:, TARGET_DM]

    gen_vols = proj_3d[:, :, TARGET_VOL]  # (n_c, n_samples, 20)
    gen_dv_a1 = gen_vols[:, :, 0] - prev_vol[:, 0:1]
    gen_dv_b1 = gen_vols[:, :, L] - prev_vol[:, L : L + 1]
    real_dv_a1 = real_next[:, TARGET_ASK_VOL.start] - prev_vol[:, 0]
    real_dv_b1 = real_next[:, TARGET_BID_VOL.start] - prev_vol[:, L]

    cond_dv_var = np.mean(np.var(gen_vols, axis=1), axis=0)

    return {
        "n_contexts": n_c,
        "n_samples": n_samples,
        "pit_dm": conditional_pit_ks(real_dm, gen_dm, seed=seed),
        "pit_dv_ask_1": conditional_pit_ks(real_dv_a1, gen_dv_a1, seed=seed + 1),
        "pit_dv_bid_1": conditional_pit_ks(real_dv_b1, gen_dv_b1, seed=seed + 2),
        "cond_dv_var": {
            "ask_1": float(cond_dv_var[0]),
            "bid_1": float(cond_dv_var[L]),
            "mean_20": float(cond_dv_var.mean()),
        },
    }


def evaluate_stylized_facts(
    real_paths: np.ndarray,
    gen_paths: np.ndarray,
    *,
    step_s: float,
    start_t_ns: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute stylized facts on longer rollouts (30 min / 1 h): return tails, ACFs, signature plot, depth profile, seasonality."""
    rb = np.asarray(real_paths, dtype=np.float64)
    gb = np.asarray(gen_paths, dtype=np.float64)
    if gb.ndim == 4:
        m_starts, k_paths, h_steps, dim = gb.shape
        gb_flat = gb.reshape(m_starts * k_paths, h_steps, dim)
    else:
        m_starts, k_paths = rb.shape[0], 1
        h_steps = rb.shape[1]
        gb_flat = gb

    r_dm = rb[:, :, TARGET_DM]
    g_dm = gb_flat[:, :, TARGET_DM]
    r_cum = np.concatenate([np.zeros((len(r_dm), 1)), np.cumsum(r_dm, axis=1)], axis=1)
    g_cum = np.concatenate([np.zeros((len(g_dm), 1)), np.cumsum(g_dm, axis=1)], axis=1)

    # 1. Return distributions at 2, 10, 60, 300 s (non-overlapping increments)
    return_stats: dict[str, dict[str, float]] = {}
    for hs in (2, 10, 60, 300):
        k = int(round(hs / step_s))
        n_chunks = h_steps // k if k >= 1 else 0
        if k < 1 or n_chunks < 1:
            continue
        r_inc = (r_cum[:, k : (n_chunks + 1) * k : k] - r_cum[:, 0 : n_chunks * k : k]).ravel()
        g_inc = (g_cum[:, k : (n_chunks + 1) * k : k] - g_cum[:, 0 : n_chunks * k : k]).ravel()
        r_kurt = float(kurtosis(r_inc, fisher=True)) if r_inc.std() > 1e-12 else 0.0
        g_kurt = float(kurtosis(g_inc, fisher=True)) if g_inc.std() > 1e-12 else 0.0
        return_stats[f"{hs}s"] = {
            "real_mean": float(r_inc.mean()),
            "gen_mean": float(g_inc.mean()),
            "real_std": float(r_inc.std()),
            "gen_std": float(g_inc.std()),
            "real_kurtosis": r_kurt,
            "gen_kurtosis": g_kurt,
            "real_q01": float(np.quantile(r_inc, 0.01)),
            "gen_q01": float(np.quantile(g_inc, 0.01)),
            "real_q99": float(np.quantile(r_inc, 0.99)),
            "gen_q99": float(np.quantile(g_inc, 0.99)),
            "ks": ks_distance(r_inc, g_inc),
            "w1": w1_distance(r_inc, g_inc),
        }

    # 2. Raw return autocorrelation (lags 1..10)
    ret_lags = list(range(1, min(11, h_steps - 1)))
    r_ret_acf = _pooled_autocorr(r_dm, ret_lags)
    g_ret_acf = _pooled_autocorr(g_dm, ret_lags)
    ret_acf_mae = (
        float(np.mean([abs(r_ret_acf[lag] - g_ret_acf[lag]) for lag in r_ret_acf])) if r_ret_acf else 0.0
    )

    # 3. |r| autocorrelation up to 10 minutes
    max_10m_lag = int(round(600.0 / step_s))
    candidate_lags_s = (2, 4, 10, 20, 40, 60, 120, 300, 600)
    abs_lags = sorted(
        {
            max(1, int(round(ls / step_s)))
            for ls in candidate_lags_s
            if 1 <= int(round(ls / step_s)) <= min(max_10m_lag, h_steps - 2)
        }
    )
    r_abs_acf = _pooled_autocorr(np.abs(r_dm), abs_lags)
    g_abs_acf = _pooled_autocorr(np.abs(g_dm), abs_lags)
    abs_acf_mae = (
        float(np.mean([abs(r_abs_acf[lag] - g_abs_acf[lag]) for lag in r_abs_acf])) if r_abs_acf else 0.0
    )

    # 4. Signature plot: realised variance per second E[(m_{t+h} - m_t)^2] / h vs sampling interval (2..300 s)
    signature: dict[str, dict[str, float]] = {}
    for hs in (2, 4, 10, 30, 60, 120, 300):
        k = int(round(hs / step_s))
        n_chunks = h_steps // k if k >= 1 else 0
        if k < 1 or n_chunks < 1:
            continue
        r_inc = r_cum[:, k : (n_chunks + 1) * k : k] - r_cum[:, 0 : n_chunks * k : k]
        g_inc = g_cum[:, k : (n_chunks + 1) * k : k] - g_cum[:, 0 : n_chunks * k : k]
        r_rv = float(np.mean(r_inc * r_inc) / hs)
        g_rv = float(np.mean(g_inc * g_inc) / hs)
        signature[f"{hs}s"] = {
            "real_rv_per_s": r_rv,
            "gen_rv_per_s": g_rv,
            "ratio_gen_over_real": g_rv / max(r_rv, 1e-12),
        }

    # 5. Mean depth profile by level and level-1 queue-size distribution
    r_ask_profile = rb[:, :, TARGET_ASK_VOL].mean(axis=(0, 1))
    g_ask_profile = gb_flat[:, :, TARGET_ASK_VOL].mean(axis=(0, 1))
    r_bid_profile = rb[:, :, TARGET_BID_VOL].mean(axis=(0, 1))
    g_bid_profile = gb_flat[:, :, TARGET_BID_VOL].mean(axis=(0, 1))

    r_q1 = np.concatenate([rb[:, :, TARGET_ASK_VOL.start].ravel(), rb[:, :, TARGET_BID_VOL.start].ravel()])
    g_q1 = np.concatenate([gb_flat[:, :, TARGET_ASK_VOL.start].ravel(), gb_flat[:, :, TARGET_BID_VOL.start].ravel()])

    depth_profile = {
        "ask_real": r_ask_profile.tolist(),
        "ask_gen": g_ask_profile.tolist(),
        "bid_real": r_bid_profile.tolist(),
        "bid_gen": g_bid_profile.tolist(),
        "level1_queue_ks": ks_distance(r_q1, g_q1),
        "level1_queue_w1": w1_distance(r_q1, g_q1),
        "level1_queue_real_quantiles": np.quantile(r_q1, [0.1, 0.5, 0.9]).tolist(),
        "level1_queue_gen_quantiles": np.quantile(g_q1, [0.1, 0.5, 0.9]).tolist(),
    }

    # 6. Intraday seasonality (UTC buckets)
    seasonality: dict[str, dict[str, float]] = {}
    if start_t_ns is not None and len(start_t_ns) == m_starts:
        step_ns = int(round(step_s * NS))
        step_offsets = np.arange(1, h_steps + 1, dtype=np.int64) * step_ns
        t_real = start_t_ns[:, None] + step_offsets[None, :]  # (M, H)
        hrs_real = ((t_real // NS) % 86_400) / 3600.0
        hrs_gen = np.repeat(hrs_real, k_paths, axis=0)

        r_depth = rb[:, :, TARGET_VOL].sum(axis=-1)
        g_depth = gb_flat[:, :, TARGET_VOL].sum(axis=-1)
        r_sp = rb[:, :, TARGET_SPREAD]
        g_sp = gb_flat[:, :, TARGET_SPREAD]

        for label, lo_h, hi_h in (
            ("07:30-09:30", 7.5, 9.5),
            ("09:30-11:30", 9.5, 11.5),
            ("11:30-13:30", 11.5, 13.5),
            ("13:30-15:00", 13.5, 15.01),
        ):
            mr = (hrs_real >= lo_h) & (hrs_real < hi_h)
            mg = (hrs_gen >= lo_h) & (hrs_gen < hi_h)
            if not mr.any() or not mg.any():
                continue
            seasonality[label] = {
                "n_real_steps": int(mr.sum()),
                "vol_rms_real": float(np.sqrt(np.mean(r_dm[mr] ** 2))),
                "vol_rms_gen": float(np.sqrt(np.mean(g_dm[mg] ** 2))),
                "spread_mean_real": float(np.mean(r_sp[mr])),
                "spread_mean_gen": float(np.mean(g_sp[mg])),
                "depth_mean_real": float(np.mean(r_depth[mr])),
                "depth_mean_gen": float(np.mean(g_depth[mg])),
            }

    return {
        "return_tails": return_stats,
        "return_acf": {
            "lags": list(r_ret_acf.keys()),
            "real": [r_ret_acf[k] for k in r_ret_acf],
            "gen": [g_ret_acf[k] for k in r_ret_acf],
            "mae": ret_acf_mae,
        },
        "abs_return_acf_10m": {
            "lags_steps": list(r_abs_acf.keys()),
            "lags_s": [round(k * step_s, 1) for k in r_abs_acf],
            "real": [r_abs_acf[k] for k in r_abs_acf],
            "gen": [g_abs_acf[k] for k in r_abs_acf],
            "mae": abs_acf_mae,
        },
        "signature_plot": signature,
        "depth_profile": depth_profile,
        "intraday_seasonality": seasonality,
    }


def evaluate_long_horizon(
    day_arrays: list[DayArrays],
    step_fn,
    transform: GANTransform,
    *,
    res: str,
    train_bins: dict[str, np.ndarray],
    train_median_depth: float,
    horizons: tuple[tuple[str, int], ...] = LONG_HORIZONS_S,
    n_starts: int = 200,
    n_paths: int = 4,
    seed: int = 100,
    reuse_64s: tuple[RolloutStarts, RolloutResult] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate stability across 64 s, 5 min, 30 min, and 1 h rollouts, plus stylized facts on the longest horizon."""
    dt = cfg.step_s(res)
    w = cfg.block_steps(res)
    stability: dict[str, Any] = {}
    stylized: dict[str, Any] = {}

    for hi, (h_name, h_sec) in enumerate(horizons):
        h_steps = int(round(h_sec / dt))
        t0 = time.perf_counter()
        if h_name == "64s" and reuse_64s is not None and reuse_64s[0].real_future.shape[1] == h_steps:
            starts, roll = reuse_64s
        else:
            starts = sample_rollout_starts(
                day_arrays,
                n_starts=n_starts,
                horizon_steps=h_steps,
                res=res,
                seed=seed + hi * 17,
            )
            roll = run_rollouts(
                starts,
                step_fn,
                transform,
                res=res,
                n_paths=n_paths,
                seed=seed + hi * 17 + 1,
            )

        rb = starts.real_future  # (M, H, 45)
        gb = roll.paths  # (M, K, H, 45)
        m_s, k_p, _, _ = gb.shape
        gb_flat = gb.reshape(m_s * k_p, h_steps, 45)

        # Evaluate 64 s block realism on the FINAL 64 s window of the horizon (measures degradation over time)
        real_end_blk = rb[:, -w:, :]
        gen_end_blk = gb[:, :, -w:, :]
        end_64s = evaluate_64s_blocks(real_end_blk, gen_end_blk, train_bins=train_bins)

        # Cumulative full-horizon return KS & W1
        r_h_ret = rb[:, :, TARGET_DM].sum(axis=1)
        g_h_ret = gb_flat[:, :, TARGET_DM].sum(axis=1)

        # Drift ratios: end window vs start window (non-overlapping at every horizon; target 0.8-1.25)
        drift_win = min(w, max(1, h_steps // 4))
        r_depth_start = float(rb[:, :drift_win, TARGET_VOL].sum(axis=-1).mean())
        r_depth_end = float(rb[:, -drift_win:, TARGET_VOL].sum(axis=-1).mean())
        g_depth_start = float(gb_flat[:, :drift_win, TARGET_VOL].sum(axis=-1).mean())
        g_depth_end = float(gb_flat[:, -drift_win:, TARGET_VOL].sum(axis=-1).mean())

        r_sp_start = float(rb[:, :drift_win, TARGET_SPREAD].mean())
        r_sp_end = float(rb[:, -drift_win:, TARGET_SPREAD].mean())
        g_sp_start = float(gb_flat[:, :drift_win, TARGET_SPREAD].mean())
        g_sp_end = float(gb_flat[:, -drift_win:, TARGET_SPREAD].mean())

        # Blow-up and collapse counts across all M * K simulated paths
        n_total_paths = m_s * k_p
        non_finite = ~np.isfinite(gb_flat).all(axis=(1, 2))
        real_abs_p99 = float(np.quantile(np.abs(r_h_ret), 0.99)) if len(r_h_ret) else 10.0
        price_thresh = max(500.0, 10.0 * real_abs_p99)
        price_blowup = np.abs(g_h_ret) > price_thresh

        end_depth_per_path = gb_flat[:, -w:, TARGET_VOL].sum(axis=-1).mean(axis=1)
        depth_blowup = end_depth_per_path > 5.0 * train_median_depth
        depth_collapse = end_depth_per_path < 0.1 * train_median_depth
        l1_floor_stuck = (
            (gb_flat[:, -w:, TARGET_ASK_VOL.start] <= 1.0).mean(axis=1) > 0.5
        ) | ((gb_flat[:, -w:, TARGET_BID_VOL.start] <= 1.0).mean(axis=1) > 0.5)

        end_spread_per_path = gb_flat[:, -w:, TARGET_SPREAD].mean(axis=1)
        spread_blowup = end_spread_per_path > 10.0

        any_blowup = non_finite | price_blowup | depth_blowup | spread_blowup
        any_collapse = depth_collapse | l1_floor_stuck

        stability[h_name] = {
            "horizon_s": h_sec,
            "horizon_steps": h_steps,
            "n_starts": m_s,
            "n_paths_per_start": k_p,
            "n_total_paths": n_total_paths,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "final_64s_realism_table": end_64s["realism_table"],
            "final_64s_ret_ks": end_64s["returns"][f"ret_{w}"]["ks"],
            "final_64s_spread_ks": end_64s["spread"]["ks"],
            "final_64s_abs_ret_acf_mae": end_64s["abs_ret_acf"]["mae"],
            "final_64s_regimes": end_64s["regimes"],
            "horizon_return": {
                "real_mean": float(r_h_ret.mean()),
                "gen_mean": float(g_h_ret.mean()),
                "real_std": float(r_h_ret.std()),
                "gen_std": float(g_h_ret.std()),
                "ks": ks_distance(r_h_ret, g_h_ret),
                "w1": w1_distance(r_h_ret, g_h_ret),
            },
            "drift": {
                "depth_ratio_gen_end_over_start": g_depth_end / max(g_depth_start, 1e-12),
                "depth_ratio_real_end_over_start": r_depth_end / max(r_depth_start, 1e-12),
                "depth_ratio_gen_over_real_end": g_depth_end / max(r_depth_end, 1e-12),
                "spread_ratio_gen_end_over_start": g_sp_end / max(g_sp_start, 1e-12),
                "spread_ratio_real_end_over_start": r_sp_end / max(r_sp_start, 1e-12),
                "spread_ratio_gen_over_real_end": g_sp_end / max(r_sp_end, 1e-12),
                "depth_start_gen": g_depth_start,
                "depth_end_gen": g_depth_end,
                "spread_start_gen": g_sp_start,
                "spread_end_gen": g_sp_end,
            },
            "blowup_collapse": {
                "n_non_finite": int(non_finite.sum()),
                "n_price_blowup": int(price_blowup.sum()),
                "price_blowup_thresh_ticks": round(price_thresh, 2),
                "n_depth_blowup": int(depth_blowup.sum()),
                "n_depth_collapse": int(depth_collapse.sum()),
                "n_l1_floor_stuck": int(l1_floor_stuck.sum()),
                "n_spread_blowup": int(spread_blowup.sum()),
                "n_any_blowup": int(any_blowup.sum()),
                "n_any_collapse": int(any_collapse.sum()),
                "blowup_rate": float(any_blowup.mean()),
                "collapse_rate": float(any_collapse.mean()),
            },
            "book_validity": {
                "projection_rate": roll.projection_stats.projection_rate,
                "invalid_book_rate": roll.projection_stats.invalid_book_rate,
                "parity_adjusted_rate": roll.projection_stats.n_parity_adjusted
                / max(roll.projection_stats.n_steps, 1),
            },
        }

        # Compute stylized facts on the longest horizon evaluated
        if hi == len(horizons) - 1 and h_sec >= 300:
            stylized = evaluate_stylized_facts(
                rb,
                gb,
                step_s=dt,
                start_t_ns=starts.init_t_ns,
            )
            stylized["source_horizon"] = h_name

    return stability, stylized


def compute_extrapolation_stats(
    train_days: list[DayArrays],
    eval_blocks: np.ndarray,
    *,
    block_steps: int,
) -> dict[str, dict[str, float]]:
    """Measure where eval blocks' spread, total depth, and 64 s RV fall within the training ECDF."""
    stride = max(block_steps // 2, 1)
    tr_sp: list[np.ndarray] = []
    tr_dep: list[np.ndarray] = []
    tr_rv: list[np.ndarray] = []
    for arr in train_days:
        n = len(arr)
        if n < block_steps:
            continue
        sp_s = arr.raw_step[:, TARGET_SPREAD]
        dep_s = arr.raw_step[:, TARGET_VOL].sum(axis=1)
        dm2_s = arr.raw_step[:, TARGET_DM] ** 2
        # Prefix sums compute strided block statistics in O(N) without Python loops
        c_sp = np.concatenate(([0.0], np.cumsum(sp_s)))
        c_dep = np.concatenate(([0.0], np.cumsum(dep_s)))
        c_dm2 = np.concatenate(([0.0], np.cumsum(dm2_s)))
        starts = np.arange(0, n - block_steps + 1, stride)
        ends = starts + block_steps
        tr_sp.append((c_sp[ends] - c_sp[starts]) / block_steps)
        tr_dep.append((c_dep[ends] - c_dep[starts]) / block_steps)
        tr_rv.append(np.sqrt(np.maximum(c_dm2[ends] - c_dm2[starts], 0.0)))

    train_ref = {
        "spread": np.sort(np.concatenate(tr_sp)),
        "depth": np.sort(np.concatenate(tr_dep)),
        "rv_64s": np.sort(np.concatenate(tr_rv)),
    }
    ev_sp = eval_blocks[:, :, TARGET_SPREAD].mean(axis=1)
    ev_dep = eval_blocks[:, :, TARGET_VOL].sum(axis=-1).mean(axis=1)
    ev_rv = np.sqrt(np.sum(eval_blocks[:, :, TARGET_DM] ** 2, axis=1))
    eval_map = {"spread": ev_sp, "depth": ev_dep, "rv_64s": ev_rv}

    out: dict[str, dict[str, float]] = {}
    for name, ref in train_ref.items():
        ev = eval_map[name]
        pcts = np.searchsorted(ref, ev, side="right") / max(len(ref), 1)
        p99 = float(np.quantile(ref, 0.99))
        p01 = float(np.quantile(ref, 0.01))
        out[name] = {
            "train_median": float(np.median(ref)),
            "eval_median": float(np.median(ev)),
            "eval_median_train_pct": float(np.median(pcts)),
            "eval_p95_train_pct": float(np.quantile(pcts, 0.95)),
            "share_above_train_p99": float(np.mean(ev > p99)),
            "share_below_train_p01": float(np.mean(ev < p01)),
        }
    return out


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = float(spearmanr(x, y).statistic)
    return val if np.isfinite(val) else 0.0


def evaluate_vstoxx_relationship(
    starts: RolloutStarts,
    roll: RolloutResult,
) -> dict[str, float]:
    """Compare Spearman correlation of VSTOXX level with 64 s realised volatility and spread (real vs gen)."""
    vx = starts.init_raw_ctx[:, _CTX_VX_LEVEL]
    valid = starts.init_raw_ctx[:, _CTX_VX_VALID] > 0.5
    if valid.sum() < 10 or vx[valid].std() < 1e-12:
        return {"n_valid": int(valid.sum())}

    r_rv = np.sqrt(np.sum(starts.real_future[valid, :, TARGET_DM] ** 2, axis=1))
    r_sp = starts.real_future[valid, :, TARGET_SPREAD].mean(axis=1)

    # Average across generated paths per start context so correlation matches context level
    g_rv = np.sqrt(np.sum(roll.paths[valid, :, :, TARGET_DM] ** 2, axis=2)).mean(axis=1)
    g_sp = roll.paths[valid, :, :, TARGET_SPREAD].mean(axis=(1, 2))

    vx_v = vx[valid]
    return {
        "n_valid": int(valid.sum()),
        "spearman_vx_rv_real": _safe_spearman(vx_v, r_rv),
        "spearman_vx_rv_gen": _safe_spearman(vx_v, g_rv),
        "spearman_vx_spread_real": _safe_spearman(vx_v, r_sp),
        "spearman_vx_spread_gen": _safe_spearman(vx_v, g_sp),
    }


def benchmark_simulation_cost(
    starts: RolloutStarts,
    step_fn,
    transform: GANTransform,
    *,
    res: str,
) -> dict[str, float]:
    """Measure wall-clock throughput for 64 s block generation and projected full-session runtime."""
    w = cfg.block_steps(res)
    n_bench = min(64, len(starts.init_mid))
    sub = RolloutStarts(
        day_indices=starts.day_indices[:n_bench],
        start_t=starts.start_t[:n_bench],
        init_mid=starts.init_mid[:n_bench],
        init_t_ns=starts.init_t_ns[:n_bench],
        init_hist_norm=starts.init_hist_norm[:n_bench],
        init_raw_ctx=starts.init_raw_ctx[:n_bench],
        init_trailing_dm=starts.init_trailing_dm[:n_bench],
        real_future=starts.real_future[:n_bench],
        exog_raw_ctx=None,
    )
    # Warm-up call
    _ = run_rollouts(sub, step_fn, transform, res=res, horizon_steps=4, n_paths=1, seed=999)
    t0 = time.perf_counter()
    _ = run_rollouts(sub, step_fn, transform, res=res, horizon_steps=w, n_paths=8, seed=1000)
    elapsed = time.perf_counter() - t0
    n_blocks = n_bench * 8
    ms_per_block = 1000.0 * elapsed / max(n_blocks, 1)
    # Full session (07:30-15:00 UTC) = 27,000 s = 27,000 / 64 blocks
    session_blocks = 27_000.0 / cfg.BLOCK_S
    return {
        "bench_blocks": n_blocks,
        "bench_elapsed_s": round(elapsed, 3),
        "ms_per_64s_block": round(ms_per_block, 3),
        "est_s_per_full_session_batched": round(ms_per_block * session_blocks / 1000.0, 2),
    }


def evaluate_period(
    label: str,
    day_arrays: list[DayArrays],
    step_fn,
    transform: GANTransform,
    *,
    res: str,
    train_bins: dict[str, np.ndarray],
    train_days: list[DayArrays],
    train_median_depth: float,
    n_pairs: int = 20_000,
    n_starts: int = 2_000,
    n_paths: int = 20,
    n_forecast_starts: int = 200,
    n_forecast_paths: int = 200,
    n_boot: int = 100,
    long_horizons: tuple[tuple[str, int], ...] = LONG_HORIZONS_S,
    n_long_starts: int = 500,
    n_long_paths: int = 8,
    seed: int = 42,
    pair_seed_offset: int = 20,
    start_seed_offset: int = 30,
    forecast_seed_offset: int = 40,
) -> tuple[dict[str, Any], RolloutStarts, RolloutResult]:
    """Run complete one-step, 64 s block, forecast, long-horizon, and extrapolation evaluation on one period."""
    w = cfg.block_steps(res)
    t0 = time.perf_counter()

    pairs = sample_fixed_pairs(day_arrays, n_pairs=n_pairs, history_steps=w, seed=seed + pair_seed_offset)
    starts = sample_rollout_starts(
        day_arrays, n_starts=n_starts, horizon_steps=w, res=res, seed=seed + start_seed_offset
    )
    fc_starts = sample_rollout_starts(
        day_arrays, n_starts=n_forecast_starts, horizon_steps=w, res=res, seed=seed + forecast_seed_offset
    )

    rng = np.random.default_rng(seed)
    raw_gen = step_fn(
        pairs["state_norm"], pairs["flow_norm"], pairs["hist_norm"], pairs["ctx_norm"], rng
    )
    proj_gen, _, step_stats = project_target(raw_gen, prev_mid=pairs["prev_mid"])
    one_step = evaluate_one_step(
        pairs["prev_raw_state"], pairs["real_next_raw"], proj_gen, train_bins=train_bins
    )
    calibration = evaluate_conditional_calibration(
        step_fn, pairs, n_contexts=500, n_samples=64, seed=seed + 5
    )

    roll_64s = run_rollouts(starts, step_fn, transform, res=res, n_paths=n_paths, seed=seed + 2)
    blocks_64s = evaluate_64s_blocks(starts.real_future, roll_64s.paths, train_bins=train_bins)
    blocks_64s["microstructure_path_shape"] = evaluate_microstructure_and_path_shape(
        starts.real_future, roll_64s.paths
    )
    blocks_64s["bootstrap_ci95"] = compute_block_bootstrap_cis(
        starts.real_future, roll_64s.paths, train_bins=train_bins, n_boot=n_boot, seed=seed + 7
    )

    fc_roll = run_rollouts(fc_starts, step_fn, transform, res=res, n_paths=n_forecast_paths, seed=seed + 3)
    forecast = evaluate_probabilistic_forecast(
        fc_starts.real_future, fc_roll.paths, step_s=cfg.step_s(res), horizons_s=(2, 4, 10, 20, 30, 60)
    )

    long_stab, stylized = evaluate_long_horizon(
        day_arrays,
        step_fn,
        transform,
        res=res,
        train_bins=train_bins,
        train_median_depth=train_median_depth,
        horizons=long_horizons,
        n_starts=n_long_starts,
        n_paths=n_long_paths,
        seed=seed + 100,
        reuse_64s=(starts, roll_64s),
    )

    extrap = compute_extrapolation_stats(train_days, starts.real_future, block_steps=w)
    vx_rel = evaluate_vstoxx_relationship(starts, roll_64s)

    payload = {
        "period": label,
        "n_days": len(day_arrays),
        "days": [a.day.isoformat() for a in day_arrays],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "one_step": one_step,
        "conditional_calibration": calibration,
        "blocks_64s": blocks_64s,
        "forecast": forecast,
        "book_validity": {
            "one_step_projection_rate": step_stats.projection_rate,
            "one_step_invalid_rate": step_stats.invalid_book_rate,
            "one_step_parity_rate": step_stats.n_parity_adjusted / max(step_stats.n_steps, 1),
            "rollout_64s_projection_rate": roll_64s.projection_stats.projection_rate,
            "rollout_64s_invalid_rate": roll_64s.projection_stats.invalid_book_rate,
            "rollout_64s_parity_rate": roll_64s.projection_stats.n_parity_adjusted
            / max(roll_64s.projection_stats.n_steps, 1),
        },
        "long_horizon": long_stab,
        "stylized_facts": stylized,
        "extrapolation": extrap,
        "vstoxx_relationship": vx_rel,
    }
    return payload, starts, roll_64s


def _bold_if_best(text: str, score: float, best_score: float, *, enable: bool) -> str:
    """Wrap `text` in Markdown bold when `enable` is True and `score` matches `best_score`."""
    if enable and np.isfinite(score) and np.isfinite(best_score) and abs(score - best_score) <= 1e-12:
        return f"**{text}**"
    return text


def build_comparison_markdown(
    eval_result: dict[str, Any],
    baselines: dict[str, Any] | None = None,
) -> str:
    """Render side-by-side Baselines vs LOB GAN, Long-Horizon, and April vs June Markdown tables."""
    meta = eval_result["meta"]
    val_ck = eval_result["val_checkpoint"]
    val_bv = eval_result["val_book_validity"]
    test = eval_result["test"]
    stress = eval_result.get("stress")

    cfg_name = meta.get("config_name")
    cfg_line = f"- **Config**: `{cfg_name}`" if cfg_name else None
    lines: list[str] = [
        f"# LOB GAN Evaluation — Split {meta['split']} ({meta['res']})",
        "",
        *([cfg_line] if cfg_line else []),
        f"- **Run**: `{Path(meta['run_dir']).name}` (`{meta['checkpoint']}`, step `{meta['step']:,}`, "
        f"val score `{val_ck['score']:.4f}`, seed `{meta['seed']}`)",
        f"- **Parameters**: {meta['parameter_counts']['total']:,} "
        f"(history GRU {meta['parameter_counts']['history_gru']:,}, "
        f"G {meta['parameter_counts']['generator']:,}, D {meta['parameter_counts']['critic']:,})",
        f"- **Simulation speed**: {eval_result['cost']['ms_per_64s_block']:.2f} ms / 64 s block "
        f"(~{eval_result['cost']['est_s_per_full_session_batched']:.2f} s / full session batched)",
        "",
    ]

    # Collect rows for Baselines vs LOB GAN tables
    models_rows: list[tuple[str, dict[str, Any]]] = []
    if baselines is not None and "models" in baselines:
        for b_key, label in (("persistence", "Persistence"), ("var1", "Gaussian VAR(1)"), ("knn", "k-NN (k=50)")):
            if b_key in baselines["models"]:
                m = baselines["models"][b_key]
                models_rows.append(
                    (
                        label,
                        {
                            "val_checkpoint": m["val_checkpoint"],
                            "val_bv": m["val_book_validity"],
                            "one_step": m["test_one_step"],
                            "blocks_64s": m["test_64s_blocks"],
                            "forecast": m["test_forecast"],
                            "test_bv": m["test_book_validity"],
                        },
                    )
                )

    gan_label = f"LOB GAN ({cfg_name}, step {meta['step']:,})" if cfg_name else f"LOB GAN (step {meta['step']:,})"
    models_rows.append(
        (
            gan_label,
            {
                "val_checkpoint": val_ck,
                "val_bv": val_bv,
                "one_step": test["one_step"],
                "blocks_64s": test["blocks_64s"],
                "forecast": test["forecast"],
                "test_bv": {
                    "one_step_projection_rate": test["book_validity"]["one_step_projection_rate"],
                    "one_step_invalid_rate": test["book_validity"]["one_step_invalid_rate"],
                    "rollout_projection_rate": test["book_validity"]["rollout_64s_projection_rate"],
                    "rollout_invalid_rate": test["book_validity"]["rollout_64s_invalid_rate"],
                },
            },
        )
    )
    highlight = len(models_rows) > 1

    # Table 1: Validation & Test One-Step Realism + Book Validity (lower error/rate or closer to real is better)
    t1_scores: list[dict[str, float]] = []
    for _, row in models_rows:
        vc = row["val_checkpoint"]
        os_m = row["one_step"]["marginals"]
        zm = row["one_step"]["zero_move"]
        dvc = row["one_step"]["dv_corr"]
        tbv = row["test_bv"]
        t1_scores.append(
            {
                "val_score": round(vc["score"], 4),
                "val_dm": round(vc["one_step_ks"]["dm"], 4),
                "val_sp": round(vc["one_step_ks"]["spread"], 4),
                "test_dm": round(os_m["dm"]["ks"], 4),
                "test_sp": round(os_m["spread"]["ks"], 4),
                "test_dv_a1": round(os_m["dv_ask_1"]["ks"], 4),
                "p0_gap": abs(round(zm["p_zero_gen"], 3) - round(zm["p_zero_real"], 3)),
                "dv_adj_gap": abs(round(dvc["adjacent_mean_gen"], 3) - round(dvc["adjacent_mean_real"], 3)),
                "proj": round(100.0 * tbv["rollout_projection_rate"], 2),
                "invalid": round(100.0 * tbv["rollout_invalid_rate"], 1),
            }
        )
    t1_best = {k: min(s[k] for s in t1_scores) for k in t1_scores[0]}

    lines += [
        "## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism",
        "",
        "| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (label, row), sc in zip(models_rows, t1_scores, strict=True):
        vc = row["val_checkpoint"]
        os_m = row["one_step"]["marginals"]
        zm = row["one_step"]["zero_move"]
        dvc = row["one_step"]["dv_corr"]
        tbv = row["test_bv"]
        b1 = lambda txt, key: _bold_if_best(txt, sc[key], t1_best[key], enable=highlight)
        p0_gen_s = b1(f"{zm['p_zero_gen']:.3f}", "p0_gap")
        dv_adj_s = b1(f"{dvc['adjacent_mean_gen']:+.3f}", "dv_adj_gap")
        cells = [
            label,
            b1(f"{vc['score']:.4f}", "val_score"),
            b1(f"{vc['one_step_ks']['dm']:.4f}", "val_dm"),
            b1(f"{vc['one_step_ks']['spread']:.4f}", "val_sp"),
            b1(f"{os_m['dm']['ks']:.4f}", "test_dm"),
            b1(f"{os_m['spread']['ks']:.4f}", "test_sp"),
            b1(f"{os_m['dv_ask_1']['ks']:.4f}", "test_dv_a1"),
            f"{p0_gen_s} ({zm['p_zero_real']:.3f})",
            f"{dv_adj_s} ({dvc['adjacent_mean_real']:+.3f})",
            b1(f"{100.0 * tbv['rollout_projection_rate']:.2f}%", "proj"),
            b1(f"{100.0 * tbv['rollout_invalid_rate']:.1f}%", "invalid"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Table 2: Test 64 s Block Realism & Forecasting (for joint DiffLOB table)
    w = cfg.block_steps(meta["res"])
    t2_scores: list[dict[str, float]] = []
    for _, row in models_rows:
        b64 = row["blocks_64s"]
        pr = b64["realism_table"]["price_realism"]
        vr = b64["realism_table"]["volume_realism"]
        ret_key = f"ret_{w}" if f"ret_{w}" in b64["returns"] else list(b64["returns"].keys())[-1]
        fc = row["forecast"]
        t2_scores.append(
            {
                "p_ks": round(pr["ks"], 4),
                "p_w1": round(pr["w1"], 4),
                "p_kl": round(pr["kl"], 4),
                "p_js": round(pr["js"], 4),
                "v_ks": round(vr["ks"], 4),
                "v_w1": round(vr["w1"], 2),
                "v_kl": round(vr["kl"], 4),
                "v_js": round(vr["js"], 4),
                "r64_ks": round(b64["returns"][ret_key]["ks"], 4),
                "acf_mae": round(b64["abs_ret_acf"]["mae"], 4),
                "crps_2": round(fc["2s"]["crps"], 3),
                "crps_10": round(fc["10s"]["crps"], 3),
                "crps_60": round(fc["60s"]["crps"], 3),
                "cov_2_err": abs(round(fc["2s"]["coverage_80"], 3) - 0.80),
                "cov_10_err": abs(round(fc["10s"]["coverage_80"], 3) - 0.80),
                "cov_60_err": abs(round(fc["60s"]["coverage_80"], 3) - 0.80),
            }
        )
    t2_best = {k: min(s[k] for s in t2_scores) for k in t2_scores[0]}

    lines += [
        "## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)",
        "",
        "| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (label, row), sc in zip(models_rows, t2_scores, strict=True):
        b64 = row["blocks_64s"]
        pr = b64["realism_table"]["price_realism"]
        vr = b64["realism_table"]["volume_realism"]
        ret_key = f"ret_{w}" if f"ret_{w}" in b64["returns"] else list(b64["returns"].keys())[-1]
        r64_ks = b64["returns"][ret_key]["ks"]
        acf_mae = b64["abs_ret_acf"]["mae"]
        fc = row["forecast"]
        b2 = lambda txt, key: _bold_if_best(txt, sc[key], t2_best[key], enable=highlight)
        crps_str = " / ".join(
            [
                b2(f"{fc['2s']['crps']:.3f}", "crps_2"),
                b2(f"{fc['10s']['crps']:.3f}", "crps_10"),
                b2(f"{fc['60s']['crps']:.3f}", "crps_60"),
            ]
        )
        cov_str = " / ".join(
            [
                b2(f"{fc['2s']['coverage_80']:.3f}", "cov_2_err"),
                b2(f"{fc['10s']['coverage_80']:.3f}", "cov_10_err"),
                b2(f"{fc['60s']['coverage_80']:.3f}", "cov_60_err"),
            ]
        )
        cells = [
            label,
            b2(f"{pr['ks']:.4f}", "p_ks"),
            b2(f"{pr['w1']:.4f}", "p_w1"),
            b2(f"{pr['kl']:.4f}", "p_kl"),
            b2(f"{pr['js']:.4f}", "p_js"),
            b2(f"{vr['ks']:.4f}", "v_ks"),
            b2(f"{vr['w1']:.2f}", "v_w1"),
            b2(f"{vr['kl']:.4f}", "v_kl"),
            b2(f"{vr['js']:.4f}", "v_js"),
            b2(f"{r64_ks:.4f}", "r64_ks"),
            b2(f"{acf_mae:.4f}", "acf_mae"),
            crps_str,
            cov_str,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    ci = test["blocks_64s"].get("bootstrap_ci95") or {}
    if "price_realism_ks" in ci and "volume_realism_ks" in ci:
        p_ci = ci["price_realism_ks"]
        v_ci = ci["volume_realism_ks"]
        lines.append("")
        lines.append(
            f"_LOB GAN 95% bootstrap CIs (over test contexts): "
            f"Price KS = {p_ci['point']:.4f} [{p_ci['ci95_lo']:.4f}, {p_ci['ci95_hi']:.4f}], "
            f"Volume KS = {v_ci['point']:.4f} [{v_ci['ci95_lo']:.4f}, {v_ci['ci95_hi']:.4f}]._"
        )
    lines.append("")

    # Table 3: Long-Horizon Stability (Test / June)
    lines += [
        "## 3. Long-Horizon Stability — Test (June)",
        "",
        "| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for h_name, h_data in test["long_horizon"].items():
        rt = h_data["final_64s_realism_table"]
        hr = h_data["horizon_return"]
        dr = h_data["drift"]
        bc = h_data["blowup_collapse"]
        bv = h_data["book_validity"]
        lines.append(
            f"| {h_name} | {rt['price_realism']['ks']:.4f} | {rt['volume_realism']['ks']:.4f} | "
            f"{hr['ks']:.4f} | {hr['gen_std']:.2f} / {hr['real_std']:.2f} | "
            f"{dr['depth_ratio_gen_end_over_start']:.3f} | {dr['spread_ratio_gen_end_over_start']:.3f} | "
            f"{100.0 * bv['projection_rate']:.2f}% | {bc['n_any_blowup']} / {bc['n_any_collapse']} (of {h_data['n_total_paths']}) |"
        )
    lines.append("")

    # Table 4: April Stress Test vs June Test
    if stress is not None:
        lines += [
            "## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)",
            "",
            "| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for p_label, p_data in (("Test (June)", test), ("Stress (April)", stress)):
            os_m = p_data["one_step"]["marginals"]
            zm = p_data["one_step"]["zero_move"]
            rt64 = p_data["blocks_64s"]["realism_table"]
            fc60 = p_data["forecast"]["60s"]
            h30 = p_data["long_horizon"].get("30min")
            p30 = f"{h30['final_64s_realism_table']['price_realism']['ks']:.4f}" if h30 else "n/a"
            dd30 = f"{h30['drift']['depth_ratio_gen_end_over_start']:.3f}" if h30 else "n/a"
            sd30 = f"{h30['drift']['spread_ratio_gen_end_over_start']:.3f}" if h30 else "n/a"
            ex_rv = p_data["extrapolation"]["rv_64s"]
            lines.append(
                f"| {p_label} | {os_m['dm']['ks']:.4f} | {os_m['spread']['ks']:.4f} | "
                f"{zm['p_zero_gen']:.3f} ({zm['p_zero_real']:.3f}) | "
                f"{rt64['price_realism']['ks']:.4f} | {rt64['volume_realism']['ks']:.4f} | "
                f"{fc60['crps']:.3f} ({fc60['coverage_80']:.3f}) | {p30} | {dd30} | {sd30} | "
                f"{ex_rv['eval_median']:.2f} ({100.0 * ex_rv['eval_median_train_pct']:.1f}%) |"
            )
        lines.append("")

    realism_md = build_realism_markdown(eval_result)
    if realism_md:
        lines.append(realism_md)
        lines.append("")

    return "\n".join(lines)


def evaluate_run(
    run_dir: Path,
    *,
    checkpoint_name: str = "best.pt",
    device: str = "auto",
    baselines_path: Path | None = None,
    n_val_pairs: int = 20_000,
    n_val_starts: int = 500,
    n_test_pairs: int = 20_000,
    n_test_starts: int = 2_000,
    n_test_paths: int = 20,
    n_forecast_starts: int = 200,
    n_forecast_paths: int = 200,
    n_long_starts: int = 500,
    n_long_paths: int = 8,
    n_boot: int = 100,
    seed: int = 42,
    run_stress: bool = True,
    out_dir: Path | None = None,
    report_dir: Path | None = DEFAULT_REPORT_DIR,
) -> dict[str, Any]:
    """Run the full evaluation pipeline for a trained LOB GAN run directory and write JSON + Markdown outputs."""
    t_total = time.perf_counter()
    ema, tf, meta, dev = load_ema_checkpoint(run_dir, checkpoint_name=checkpoint_name, device=device)
    split = meta["split"]
    res = meta["res"]
    w = cfg.block_steps(res)

    print(
        f"[eval] run={Path(run_dir).name} ckpt={checkpoint_name} (step {meta['step']:,}) "
        f"split={split} res={res} device={dev}"
    )

    days = cfg.available_days()
    sp = cfg.split_days(split, days)

    print(f"[eval] loading train ({len(sp['train'])}d), val ({len(sp['val'])}d), test ({len(sp['test'])}d)...")
    train_arrs = [load_day_arrays(d, res, tf) for d in sp["train"]]
    val_arrs = [load_day_arrays(d, res, tf) for d in sp["val"]]
    test_arrs = [load_day_arrays(d, res, tf) for d in sp["test"]]

    print("[eval] fitting train-quantile bins and reference depth...")
    train_bins = fit_train_quantile_bins([a.raw_step for a in train_arrs], block_steps=w)
    train_depths = np.concatenate([a.raw_step[:, TARGET_VOL].sum(axis=1) for a in train_arrs])
    train_median_depth = float(np.median(train_depths))

    step_fn = make_gan_step_sampler(ema, tf, dev)

    # 1. Validation checkpoint score on the exact same protocol/seeds as baselines.py
    print("[eval] computing validation checkpoint score...")
    val_pairs = sample_fixed_pairs(val_arrs, n_pairs=n_val_pairs, history_steps=w, seed=seed)
    val_starts = sample_rollout_starts(val_arrs, n_starts=n_val_starts, horizon_steps=w, res=res, seed=seed + 10)
    rng_v = np.random.default_rng(seed)
    val_raw = step_fn(
        val_pairs["state_norm"], val_pairs["flow_norm"], val_pairs["hist_norm"], val_pairs["ctx_norm"], rng_v
    )
    val_proj, _, val_step_stats = project_target(val_raw, prev_mid=val_pairs["prev_mid"])
    val_roll = run_rollouts(val_starts, step_fn, tf, res=res, n_paths=1, seed=seed + 1)
    val_ckpt = compute_checkpoint_score(
        val_pairs["prev_raw_state"],
        val_pairs["real_next_raw"],
        val_proj,
        val_starts.real_future,
        val_roll.paths,
    )
    val_bv = {
        "one_step_projection_rate": val_step_stats.projection_rate,
        "one_step_invalid_rate": val_step_stats.invalid_book_rate,
        "rollout_projection_rate": val_roll.projection_stats.projection_rate,
        "rollout_invalid_rate": val_roll.projection_stats.invalid_book_rate,
    }

    # 2. Test period (June on Split A)
    print("[eval] evaluating test period (one-step, 64 s, forecasting, 64 s -> 1 h stability)...")
    test_payload, test_starts, _ = evaluate_period(
        "test",
        test_arrs,
        step_fn,
        tf,
        res=res,
        train_bins=train_bins,
        train_days=train_arrs,
        train_median_depth=train_median_depth,
        n_pairs=n_test_pairs,
        n_starts=n_test_starts,
        n_paths=n_test_paths,
        n_forecast_starts=n_forecast_starts,
        n_forecast_paths=n_forecast_paths,
        n_boot=n_boot,
        long_horizons=LONG_HORIZONS_S,
        n_long_starts=n_long_starts,
        n_long_paths=n_long_paths,
        seed=seed,
    )

    # 3. Stress period (April tariff shock on Split A)
    stress_payload: dict[str, Any] | None = None
    if run_stress and "stress" in sp and sp["stress"]:
        print(f"[eval] evaluating April stress period ({len(sp['stress'])}d)...")
        stress_arrs = [load_day_arrays(d, res, tf) for d in sp["stress"]]
        stress_horizons = tuple(h for h in LONG_HORIZONS_S if h[1] <= 1800)
        stress_payload, _, _ = evaluate_period(
            "stress",
            stress_arrs,
            step_fn,
            tf,
            res=res,
            train_bins=train_bins,
            train_days=train_arrs,
            train_median_depth=train_median_depth,
            n_pairs=n_test_pairs,
            n_starts=n_test_starts,
            n_paths=n_test_paths,
            n_forecast_starts=n_forecast_starts,
            n_forecast_paths=n_forecast_paths,
            n_boot=n_boot,
            long_horizons=stress_horizons,
            n_long_starts=n_long_starts,
            n_long_paths=n_long_paths,
            seed=seed + 500,
        )

    # 4. Simulation throughput cost
    cost = benchmark_simulation_cost(test_starts, step_fn, tf, res=res)

    # 5. Load baselines for side-by-side comparison table
    b_path = (
        cfg.OUT_DIR / "lobgan" / "baselines" / f"split_{split}_{res}.json"
        if baselines_path is None
        else Path(baselines_path)
    )
    baselines = json.loads(b_path.read_text()) if b_path.is_file() else None

    result: dict[str, Any] = {
        "meta": meta,
        "eval_config": {
            "seed": seed,
            "n_val_pairs": n_val_pairs,
            "n_val_starts": n_val_starts,
            "n_test_pairs": n_test_pairs,
            "n_test_starts": n_test_starts,
            "n_test_paths": n_test_paths,
            "n_forecast_starts": n_forecast_starts,
            "n_forecast_paths": n_forecast_paths,
            "n_long_starts": n_long_starts,
            "n_long_paths": n_long_paths,
            "n_boot": n_boot,
            "train_median_depth": train_median_depth,
        },
        "total_eval_s": round(time.perf_counter() - t_total, 2),
        "val_checkpoint": val_ckpt.to_dict(),
        "val_book_validity": val_bv,
        "test": test_payload,
        "stress": stress_payload,
        "cost": cost,
        "baselines_path": str(b_path) if baselines is not None else None,
    }

    report_md = build_comparison_markdown(result, baselines=baselines)

    save_dir = Path(run_dir) if out_dir is None else Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(checkpoint_name).stem
    run_label = Path(run_dir).name
    cfg_name = meta.get("config_name")
    if cfg_name and cfg_name not in run_label:
        file_prefix = f"{cfg_name}_{run_label}"
    else:
        file_prefix = run_label
    json_path = save_dir / f"{file_prefix}_eval_{stem}.json"
    md_path = save_dir / f"{file_prefix}_eval_{stem}.md"
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    md_path.write_text(report_md + "\n")

    saved_paths = [str(json_path), str(md_path)]
    if report_dir is not None:
        rep_dir = Path(report_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep_path = rep_dir / f"{file_prefix}_eval_{stem}.md"
        rep_path.write_text(report_md + "\n")
        rep_json_dir = rep_dir / "json"
        rep_json_dir.mkdir(parents=True, exist_ok=True)
        rep_json_path = rep_json_dir / f"{file_prefix}_eval_{stem}.json"
        rep_json_path.write_text(json.dumps(result, indent=2) + "\n")
        saved_paths.extend([str(rep_path), str(rep_json_path)])

    print(f"[eval] saved -> {', '.join(saved_paths)} ({result['total_eval_s']:.1f}s)")
    print("\n" + report_md)
    return result


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained LOB GAN checkpoint (EMA weights).")
    p.add_argument("--run-dir", type=Path, required=True, help="Path to trained run directory containing best.pt")
    p.add_argument("--checkpoint", type=str, default="best.pt", help="Checkpoint filename inside run-dir (default: best.pt)")
    p.add_argument("--device", type=str, default="auto", help="Execution device (auto|cpu|mps|cuda)")
    p.add_argument("--baselines", type=Path, default=None, help="Path to baselines JSON for comparison table")
    p.add_argument("--n-val-pairs", type=int, default=20_000)
    p.add_argument("--n-val-starts", type=int, default=500)
    p.add_argument("--n-test-pairs", type=int, default=20_000)
    p.add_argument("--n-test-starts", type=int, default=2_000)
    p.add_argument("--n-test-paths", type=int, default=20)
    p.add_argument("--n-forecast-starts", type=int, default=200)
    p.add_argument("--n-forecast-paths", type=int, default=200)
    p.add_argument("--n-long-starts", type=int, default=500)
    p.add_argument("--n-long-paths", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-stress", action="store_true", help="Skip April stress evaluation")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON/MD (defaults to --run-dir)")
    p.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for saving a named Markdown report copy (default: code/reports)",
    )
    p.add_argument("--no-report", action="store_true", help="Do not write a Markdown copy to --report-dir")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    evaluate_run(
        args.run_dir,
        checkpoint_name=args.checkpoint,
        device=args.device,
        baselines_path=args.baselines,
        n_val_pairs=args.n_val_pairs,
        n_val_starts=args.n_val_starts,
        n_test_pairs=args.n_test_pairs,
        n_test_starts=args.n_test_starts,
        n_test_paths=args.n_test_paths,
        n_forecast_starts=args.n_forecast_starts,
        n_forecast_paths=args.n_forecast_paths,
        n_long_starts=args.n_long_starts,
        n_long_paths=args.n_long_paths,
        n_boot=args.n_boot,
        seed=args.seed,
        run_stress=not args.no_stress,
        out_dir=args.out_dir,
        report_dir=None if args.no_report else args.report_dir,
    )
