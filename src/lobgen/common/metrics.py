"""Shared evaluation metrics for LOB GAN and DiffLOB.

Includes:
  - KS, Wasserstein-1, KL, JS (KL/JS on 100 train-quantile bins with 1e-8 smoothing)
  - Bootstrap 95% confidence intervals over contexts
  - Four-regime block statistics (trend, volatility, liquidity, imbalance)
  - One-step and 64 s block realism diagnostics, CRPS and 80% interval coverage
  - Composite validation checkpoint selection score
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from lobgen.common.transforms import (
    L,
    STATE_ASK_VOL,
    STATE_BID_VOL,
    STATE_SPREAD,
    STATE_VOL,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_STATE,
    TARGET_VOL,
)

KL_JS_BINS = 100
KL_JS_EPS = 1e-8

# Flow indices inside TARGET_FLOW (5-d): [log1p(n_upd), log1p(n_trd), asinh(signed_vol), asinh(ofi_1), asinh(ofi_10)]
_FLOW_N_TRD = TARGET_FLOW.start + 1
_FLOW_SIGNED_VOL = TARGET_FLOW.start + 2

# Level indices (0-based) for one-step volume-change diagnostics: levels 1, 2, 5, 10 per side
ONE_STEP_DV_LEVELS = (0, 1, 4, 9)

# Checkpoint score quantities: 8 one-step KS terms
CHECKPOINT_KS_NAMES = (
    "dm",
    "spread",
    "dv_ask_1",
    "dv_bid_1",
    "v_ask_1",
    "v_bid_1",
    "n_trd",
    "signed_vol",
)


def compute_quantile_bins(train_values: np.ndarray, n_bins: int = KL_JS_BINS) -> np.ndarray:
    """Compute strictly increasing bin edges from training quantiles (handles discrete ties)."""
    x = np.asarray(train_values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("train_values has no finite entries")
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    inner = np.unique(np.quantile(x, qs[1:-1]))
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    return edges


def fit_train_quantile_bins(
    raw_steps_list: list[np.ndarray],
    *,
    block_steps: int,
    horizons: tuple[int, ...] | None = None,
    n_bins: int = KL_JS_BINS,
    stride_steps: int | None = None,
) -> dict[str, np.ndarray]:
    """Fit 100-bin train-quantile edges for all one-step and 64 s block quantities strictly on training days.

    Args:
        raw_steps_list: list of per-day raw step arrays, each (N_d, 45) inside 07:30-15:00 UTC.
        block_steps:    steps per 64 s block (32 / 64 / 128).
        horizons:       return horizons inside a 64 s block (defaults to (1, 4, 16, block_steps)).
        stride_steps:   stride when sampling training 64 s blocks (defaults to max(block_steps // 4, 1)).
    """
    if horizons is None:
        horizons = tuple(sorted({h for h in (1, 4, 16, block_steps) if 1 <= h <= block_steps}))
    stride = max(block_steps // 4, 1) if stride_steps is None else stride_steps

    all_steps = np.concatenate(raw_steps_list, axis=0)
    dv_chunks = [arr[1:, TARGET_VOL] - arr[:-1, TARGET_VOL] for arr in raw_steps_list if len(arr) > 1]
    all_dv = np.concatenate(dv_chunks, axis=0)

    bins: dict[str, np.ndarray] = {
        "dm": compute_quantile_bins(all_steps[:, TARGET_DM], n_bins),
        "spread": compute_quantile_bins(all_steps[:, TARGET_SPREAD], n_bins),
        "n_trd": compute_quantile_bins(_raw_n_trd(all_steps[:, _FLOW_N_TRD]), n_bins),
        "signed_vol": compute_quantile_bins(_raw_signed_vol(all_steps[:, _FLOW_SIGNED_VOL]), n_bins),
        "v_ask_1": compute_quantile_bins(all_steps[:, TARGET_ASK_VOL.start], n_bins),
        "v_bid_1": compute_quantile_bins(all_steps[:, TARGET_BID_VOL.start], n_bins),
    }
    for lvl in ONE_STEP_DV_LEVELS:
        bins[f"dv_ask_{lvl + 1}"] = compute_quantile_bins(all_dv[:, lvl], n_bins)
        bins[f"dv_bid_{lvl + 1}"] = compute_quantile_bins(all_dv[:, L + lvl], n_bins)
    for lvl in range(L):
        bins[f"ask_vol_{lvl + 1}"] = compute_quantile_bins(all_steps[:, TARGET_ASK_VOL.start + lvl], n_bins)
        bins[f"bid_vol_{lvl + 1}"] = compute_quantile_bins(all_steps[:, TARGET_BID_VOL.start + lvl], n_bins)

    # Sample 64 s blocks from training days for multi-step returns and regimes
    block_list = []
    for arr in raw_steps_list:
        n = len(arr)
        for s in range(0, n - block_steps + 1, stride):
            block_list.append(arr[s : s + block_steps])
    if block_list:
        blocks = np.stack(block_list, axis=0)
        cum = np.cumsum(blocks[:, :, TARGET_DM], axis=1)
        for h in horizons:
            vals = blocks[:, :, TARGET_DM].ravel() if h == 1 else cum[:, h - 1]
            bins[f"ret_{h}"] = compute_quantile_bins(vals, n_bins)
        reg = compute_block_regimes(blocks)
        for name in ("trend", "volatility", "rv", "liquidity", "imbalance"):
            bins[f"regime_{name}"] = compute_quantile_bins(reg[name].ravel(), n_bins)
    return bins


def ks_distance(real: np.ndarray, gen: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic."""
    r = np.asarray(real, dtype=np.float64).ravel()
    g = np.asarray(gen, dtype=np.float64).ravel()
    return float(ks_2samp(r, g).statistic)


def w1_distance(real: np.ndarray, gen: np.ndarray) -> float:
    """1D Wasserstein-1 (earth mover's) distance."""
    r = np.asarray(real, dtype=np.float64).ravel()
    g = np.asarray(gen, dtype=np.float64).ravel()
    return float(wasserstein_distance(r, g))


def kl_js_distance(
    real: np.ndarray,
    gen: np.ndarray,
    *,
    bin_edges: np.ndarray | None = None,
    n_bins: int = KL_JS_BINS,
    eps: float = KL_JS_EPS,
) -> tuple[float, float]:
    """Histogram KL(real || gen) and JS(real, gen) on train-quantile bins with `eps` smoothing."""
    r = np.asarray(real, dtype=np.float64).ravel()
    g = np.asarray(gen, dtype=np.float64).ravel()
    edges = compute_quantile_bins(r, n_bins=n_bins) if bin_edges is None else np.asarray(bin_edges, dtype=np.float64)

    hr, _ = np.histogram(r, bins=edges)
    hg, _ = np.histogram(g, bins=edges)
    pr = hr.astype(np.float64) / max(hr.sum(), 1) + eps
    pg = hg.astype(np.float64) / max(hg.sum(), 1) + eps
    pr /= pr.sum()
    pg /= pg.sum()

    kl = float(np.sum(pr * np.log(pr / pg)))
    m = 0.5 * (pr + pg)
    js = float(0.5 * np.sum(pr * np.log(pr / m)) + 0.5 * np.sum(pg * np.log(pg / m)))
    return kl, js


def all_distances(
    real: np.ndarray,
    gen: np.ndarray,
    *,
    bin_edges: np.ndarray | None = None,
    n_bins: int = KL_JS_BINS,
    eps: float = KL_JS_EPS,
) -> dict[str, float]:
    """Compute KS, W1, KL, JS between two 1D empirical distributions."""
    kl, js = kl_js_distance(real, gen, bin_edges=bin_edges, n_bins=n_bins, eps=eps)
    return {
        "ks": ks_distance(real, gen),
        "w1": w1_distance(real, gen),
        "kl": kl,
        "js": js,
    }


def bootstrap_ci(
    n_items: int,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap point estimate and (1 - alpha) percentile interval by resampling indices [0..n_items)."""
    full = np.arange(n_items)
    point = float(stat_fn(full))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_items, size=n_items)
        draws[i] = float(stat_fn(idx))
    lo = float(np.quantile(draws, alpha / 2.0))
    hi = float(np.quantile(draws, 1.0 - alpha / 2.0))
    return point, lo, hi


def _raw_n_trd(flow_col: np.ndarray) -> np.ndarray:
    return np.expm1(np.maximum(np.asarray(flow_col, dtype=np.float64), 0.0))


def _raw_signed_vol(flow_col: np.ndarray) -> np.ndarray:
    return np.sinh(np.asarray(flow_col, dtype=np.float64))


def compute_block_regimes(raw_blocks: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the four block regimes on raw 45-d blocks of shape (..., tau, 45):

      - trend:      cumulative mid change sum(dm), shape (...)
      - volatility: std of per-step dm (ddof=0), shape (...)
      - rv:         sqrt(sum(dm^2)) over the block (for cross-resolution comparison), shape (...)
      - liquidity:  sum_{k=1..10} (v_ask_k + v_bid_k) per step, shape (..., tau)
      - imbalance:  sum_k (v_ask_k - v_bid_k) / sum_k (v_ask_k + v_bid_k) per step (ask - bid), shape (..., tau)
    """
    arr = np.asarray(raw_blocks, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != 45:
        raise ValueError(f"expected shape (..., tau, 45), got {arr.shape}")
    dm = arr[..., TARGET_DM]
    ask_vol = arr[..., TARGET_ASK_VOL]
    bid_vol = arr[..., TARGET_BID_VOL]

    trend = dm.sum(axis=-1)
    vol = dm.std(axis=-1, ddof=0)
    rv = np.sqrt(np.maximum(np.sum(dm * dm, axis=-1), 0.0))

    sum_ask = ask_vol.sum(axis=-1)
    sum_bid = bid_vol.sum(axis=-1)
    liquidity = sum_ask + sum_bid
    imbalance = (sum_ask - sum_bid) / np.maximum(liquidity, 1e-12)
    return {
        "trend": trend,
        "volatility": vol,
        "rv": rv,
        "liquidity": liquidity,
        "imbalance": imbalance,
    }


def abs_return_autocorr(dm_blocks: np.ndarray, max_lag: int = 16) -> np.ndarray:
    """Mean lag-1..max_lag autocorrelation of |dm| across blocks of shape (N, tau)."""
    arr = np.abs(np.asarray(dm_blocks, dtype=np.float64))
    if arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    tau = arr.shape[1]
    k_max = min(max_lag, tau - 2)
    if k_max < 1:
        return np.empty(0, dtype=np.float64)

    # Pooled lag correlation across all (block, t) pairs (well-defined even when individual blocks are flat).
    out = np.empty(k_max, dtype=np.float64)
    for lag in range(1, k_max + 1):
        x = arr[:, :-lag].ravel()
        y = arr[:, lag:].ravel()
        sx = x.std()
        sy = y.std()
        if sx < 1e-12 or sy < 1e-12:
            out[lag - 1] = 0.0
        else:
            out[lag - 1] = float(np.corrcoef(x, y)[0, 1])
    return out


def volume_change_corr_matrix(dv: np.ndarray) -> np.ndarray:
    """20x20 correlation matrix of one-step volume changes across [ask_1..10, bid_1..10]."""
    x = np.asarray(dv, dtype=np.float64).reshape(-1, 2 * L)
    # Guard constant columns so corrcoef never produces NaN
    std = x.std(axis=0)
    corr = np.eye(2 * L, dtype=np.float64)
    active = std > 1e-12
    if active.sum() >= 2:
        sub = np.corrcoef(x[:, active], rowvar=False)
        corr[np.ix_(active, active)] = np.nan_to_num(sub, nan=0.0)
    return corr


def spread_shares(spread: np.ndarray) -> dict[str, float]:
    """Share of spreads equal to 1 tick, 2 ticks, and >= 3 ticks."""
    s = np.rint(np.asarray(spread, dtype=np.float64)).ravel()
    return {
        "spread_1": float(np.mean(s == 1)),
        "spread_2": float(np.mean(s == 2)),
        "spread_3plus": float(np.mean(s >= 3)),
    }


def crps_empirical(y_true: np.ndarray, y_samples: np.ndarray) -> float:
    """Exact mean empirical CRPS for targets (N,) and forecast draws (N, M).

    Uses the O(M log M) identity:
      (1 / 2 M^2) sum_{j,k} |x_j - x_k| = (1 / M^2) sum_{i=0}^{M-1} (2i - M + 1) x_{(i)}.
    """
    y = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
    x = np.asarray(y_samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"expected y_samples shape ({y.shape[0]}, M), got {x.shape}")
    m = x.shape[1]
    term1 = np.mean(np.abs(x - y), axis=1)
    x_sorted = np.sort(x, axis=1)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0) / (m * m)
    term2 = x_sorted @ weights
    return float(np.mean(term1 - term2))


def interval_coverage(y_true: np.ndarray, y_samples: np.ndarray, level: float = 0.80) -> float:
    """Empirical coverage of the central `level` predictive interval (default 80%)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    x = np.asarray(y_samples, dtype=np.float64)
    alpha = 0.5 * (1.0 - level)
    lo = np.quantile(x, alpha, axis=1)
    hi = np.quantile(x, 1.0 - alpha, axis=1)
    return float(np.mean((y >= lo) & (y <= hi)))


def conditional_pit_ks(y_true: np.ndarray, y_samples: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Randomised PIT values for discrete/continuous targets against conditional draws (N, M)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
    x = np.asarray(y_samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    below = np.mean(x < y, axis=1)
    equal = np.mean(x == y, axis=1)
    pit = below + rng.uniform(0.0, 1.0, size=len(below)) * equal
    # KS distance to Uniform(0, 1)
    pit_sorted = np.sort(pit)
    n = len(pit_sorted)
    grid = np.arange(1, n + 1, dtype=np.float64) / n
    d_plus = float(np.max(grid - pit_sorted))
    d_minus = float(np.max(pit_sorted - (grid - 1.0 / n)))
    return {
        "pit_ks_uniform": max(d_plus, d_minus),
        "pit_mean": float(pit.mean()),
        "pit_std": float(pit.std()),
    }


def evaluate_one_step(
    prev_state: np.ndarray,
    real_target: np.ndarray,
    gen_target: np.ndarray,
    *,
    train_bins: dict[str, np.ndarray] | None = None,
) -> dict:
    """Evaluate one-step conditional realism (marginals, dv correlation, P(dm = 0), spread shares).

    Args:
        prev_state:  (N, 39) raw book state S_t
        real_target: (N, 45) raw real target Y_{t+1}
        gen_target:  (N, 45) raw generated (projected) target Y_{t+1}
        train_bins:  optional dict mapping quantity name -> train-quantile bin edges
    """
    bins = train_bins or {}
    ps = np.asarray(prev_state, dtype=np.float64)
    ry = np.asarray(real_target, dtype=np.float64)
    gy = np.asarray(gen_target, dtype=np.float64)

    r_dv = ry[:, TARGET_VOL] - ps[:, STATE_VOL]
    g_dv = gy[:, TARGET_VOL] - ps[:, STATE_VOL]

    quantities: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "dm": (ry[:, TARGET_DM], gy[:, TARGET_DM]),
        "spread": (ry[:, TARGET_SPREAD], gy[:, TARGET_SPREAD]),
        "n_trd": (_raw_n_trd(ry[:, _FLOW_N_TRD]), _raw_n_trd(gy[:, _FLOW_N_TRD])),
        "signed_vol": (_raw_signed_vol(ry[:, _FLOW_SIGNED_VOL]), _raw_signed_vol(gy[:, _FLOW_SIGNED_VOL])),
        "v_ask_1": (ry[:, TARGET_ASK_VOL.start], gy[:, TARGET_ASK_VOL.start]),
        "v_bid_1": (ry[:, TARGET_BID_VOL.start], gy[:, TARGET_BID_VOL.start]),
    }
    for lvl in ONE_STEP_DV_LEVELS:
        quantities[f"dv_ask_{lvl + 1}"] = (r_dv[:, lvl], g_dv[:, lvl])
        quantities[f"dv_bid_{lvl + 1}"] = (r_dv[:, L + lvl], g_dv[:, L + lvl])

    marginals = {name: all_distances(rv, gv, bin_edges=bins.get(name)) for name, (rv, gv) in quantities.items()}

    # Volume-change correlation matrix across 20 levels
    r_corr = volume_change_corr_matrix(r_dv)
    g_corr = volume_change_corr_matrix(g_dv)
    off = ~np.eye(2 * L, dtype=bool)
    adj_pairs = [(i, i + 1) for i in range(L - 1)] + [(L + i, L + i + 1) for i in range(L - 1)]
    r_adj = float(np.mean([r_corr[i, j] for i, j in adj_pairs]))
    g_adj = float(np.mean([g_corr[i, j] for i, j in adj_pairs]))

    # Zero mid-change frequency P(dm == 0)
    p0_real = float(np.mean(ry[:, TARGET_DM] == 0.0))
    p0_gen = float(np.mean(gy[:, TARGET_DM] == 0.0))

    return {
        "marginals": marginals,
        "dv_corr": {
            "offdiag_mae": float(np.mean(np.abs(r_corr[off] - g_corr[off]))),
            "frobenius": float(np.linalg.norm(r_corr - g_corr)),
            "adjacent_mean_real": r_adj,
            "adjacent_mean_gen": g_adj,
        },
        "zero_move": {
            "p_zero_real": p0_real,
            "p_zero_gen": p0_gen,
            "abs_gap": abs(p0_gen - p0_real),
        },
        "spread_shares": {
            "real": spread_shares(ry[:, TARGET_SPREAD]),
            "gen": spread_shares(gy[:, TARGET_SPREAD]),
        },
    }


def evaluate_64s_blocks(
    real_blocks: np.ndarray,
    gen_blocks: np.ndarray,
    *,
    horizons: tuple[int, ...] | None = None,
    train_bins: dict[str, np.ndarray] | None = None,
) -> dict:
    """Evaluate 64 s block rollout realism (returns, spread, volumes, |r| ACF, regimes, summary table).

    Args:
        real_blocks: (N_real, tau, 45)
        gen_blocks:  (N_gen, tau, 45) or (N_ctx, K_paths, tau, 45)
        horizons:    return horizons in steps inside the block; defaults to (1, 4, 16, tau) clipped to <= tau.
    """
    bins = train_bins or {}
    rb = np.asarray(real_blocks, dtype=np.float64)
    gb = np.asarray(gen_blocks, dtype=np.float64)
    if gb.ndim == 4:
        gb = gb.reshape(-1, gb.shape[-2], gb.shape[-1])
    if rb.ndim != 3 or gb.ndim != 3 or rb.shape[-1] != 45 or gb.shape[-1] != 45:
        raise ValueError(f"expected (N, tau, 45) blocks, got real {rb.shape} and gen {gb.shape}")
    tau = rb.shape[1]
    if gb.shape[1] != tau:
        raise ValueError(f"block lengths differ: real {tau} vs gen {gb.shape[1]}")

    if horizons is None:
        horizons = tuple(sorted({h for h in (1, 4, 16, tau) if 1 <= h <= tau}))

    # Mid-return distributions at multiple horizons inside the block
    r_cum = np.cumsum(rb[:, :, TARGET_DM], axis=1)
    g_cum = np.cumsum(gb[:, :, TARGET_DM], axis=1)
    returns_dist: dict[str, dict[str, float]] = {}
    for h in horizons:
        if h == tau:
            r_ret = r_cum[:, -1]
            g_ret = g_cum[:, -1]
        elif h == 1:
            r_ret = rb[:, :, TARGET_DM].ravel()
            g_ret = gb[:, :, TARGET_DM].ravel()
        else:
            r_ret = r_cum[:, h - 1]
            g_ret = g_cum[:, h - 1]
        key = f"ret_{h}"
        returns_dist[key] = all_distances(r_ret, g_ret, bin_edges=bins.get(key))

    # Spread and 20 level volume distributions
    spread_dist = all_distances(
        rb[:, :, TARGET_SPREAD].ravel(),
        gb[:, :, TARGET_SPREAD].ravel(),
        bin_edges=bins.get("spread"),
    )
    volumes_dist: dict[str, dict[str, float]] = {}
    for lvl in range(L):
        ak = f"ask_vol_{lvl + 1}"
        bk = f"bid_vol_{lvl + 1}"
        volumes_dist[ak] = all_distances(
            rb[:, :, TARGET_ASK_VOL.start + lvl].ravel(),
            gb[:, :, TARGET_ASK_VOL.start + lvl].ravel(),
            bin_edges=bins.get(ak),
        )
        volumes_dist[bk] = all_distances(
            rb[:, :, TARGET_BID_VOL.start + lvl].ravel(),
            gb[:, :, TARGET_BID_VOL.start + lvl].ravel(),
            bin_edges=bins.get(bk),
        )

    # Autocorrelation of |r| by lag
    r_acf = abs_return_autocorr(rb[:, :, TARGET_DM])
    g_acf = abs_return_autocorr(gb[:, :, TARGET_DM])

    # Four regimes recomputed on blocks
    r_reg = compute_block_regimes(rb)
    g_reg = compute_block_regimes(gb)
    regimes_dist = {
        name: all_distances(r_reg[name].ravel(), g_reg[name].ravel(), bin_edges=bins.get(f"regime_{name}"))
        for name in ("trend", "volatility", "rv", "liquidity", "imbalance")
    }

    # Price- and volume-realism summary table (mean across constituent quantities)
    price_items = [*returns_dist.values(), spread_dist]
    vol_items = list(volumes_dist.values())
    realism_table = {
        "price_realism": {k: float(np.mean([d[k] for d in price_items])) for k in ("ks", "w1", "kl", "js")},
        "volume_realism": {k: float(np.mean([d[k] for d in vol_items])) for k in ("ks", "w1", "kl", "js")},
    }

    return {
        "returns": returns_dist,
        "spread": spread_dist,
        "volumes": volumes_dist,
        "abs_ret_acf": {
            "real": r_acf.tolist(),
            "gen": g_acf.tolist(),
            "mae": float(np.mean(np.abs(r_acf - g_acf))) if len(r_acf) else 0.0,
        },
        "regimes": regimes_dist,
        "realism_table": realism_table,
        "spread_shares": {
            "real": spread_shares(rb[:, :, TARGET_SPREAD]),
            "gen": spread_shares(gb[:, :, TARGET_SPREAD]),
        },
    }


def evaluate_probabilistic_forecast(
    real_blocks: np.ndarray,
    gen_blocks: np.ndarray,
    *,
    step_s: float,
    horizons_s: tuple[int, ...] = (2, 10, 60),
) -> dict[str, dict[str, float]]:
    """Evaluate CRPS and 80% interval coverage on cumulative mid changes m_{t+h} - m_t.

    Args:
        real_blocks: (N_ctx, tau, 45)
        gen_blocks:  (N_ctx, M_paths, tau, 45)
        step_s:      seconds per step (2.0, 1.0, or 0.5)
        horizons_s:  forecast horizons in seconds (default 2, 10, 60 s)
    """
    rb = np.asarray(real_blocks, dtype=np.float64)
    gb = np.asarray(gen_blocks, dtype=np.float64)
    if rb.ndim != 3 or gb.ndim != 4:
        raise ValueError(f"expected real (N, tau, 45) and gen (N, M, tau, 45), got {rb.shape} and {gb.shape}")
    if rb.shape[0] != gb.shape[0]:
        raise ValueError("context counts must match")
    tau = rb.shape[1]

    r_cum = np.cumsum(rb[:, :, TARGET_DM], axis=1)
    g_cum = np.cumsum(gb[:, :, :, TARGET_DM], axis=2)

    out: dict[str, dict[str, float]] = {}
    for hs in horizons_s:
        k = int(round(hs / step_s))
        if k < 1 or k > tau:
            continue
        y_true = r_cum[:, k - 1]
        y_pred = g_cum[:, :, k - 1]
        out[f"{hs}s"] = {
            "crps": crps_empirical(y_true, y_pred),
            "coverage_80": interval_coverage(y_true, y_pred, level=0.80),
        }
    return out


@dataclass(frozen=True)
class CheckpointScore:
    """Validation checkpoint selection score."""

    total: float
    mean_one_step_ks: float
    one_step_ks: dict[str, float]
    p_zero_real: float
    p_zero_gen: float
    p_zero_gap: float
    ks_64s_return: float
    ks_64s_spread: float

    def to_dict(self) -> dict:
        return {
            "score": self.total,
            "mean_one_step_ks": self.mean_one_step_ks,
            "one_step_ks": dict(self.one_step_ks),
            "p_zero_real": self.p_zero_real,
            "p_zero_gen": self.p_zero_gen,
            "p_zero_gap": self.p_zero_gap,
            "ks_64s_return": self.ks_64s_return,
            "ks_64s_spread": self.ks_64s_spread,
        }


def compute_checkpoint_score(
    prev_state: np.ndarray,
    real_target: np.ndarray,
    gen_target: np.ndarray,
    real_blocks: np.ndarray,
    gen_blocks: np.ndarray,
) -> CheckpointScore:
    """Compute validation checkpoint score:

    score = (1/8) * sum_q KS_q
            + |P_gen(dm = 0) - P_real(dm = 0)|
            + KS(64 s return)
            + KS(spread after 64 s)

    where q in {dm, spread, dv_ask_1, dv_bid_1, v_ask_1, v_bid_1, n_trd, signed_vol}.
    """
    ps = np.asarray(prev_state, dtype=np.float64)
    ry = np.asarray(real_target, dtype=np.float64)
    gy = np.asarray(gen_target, dtype=np.float64)
    rb = np.asarray(real_blocks, dtype=np.float64)
    gb = np.asarray(gen_blocks, dtype=np.float64)
    if gb.ndim == 4:
        gb = gb.reshape(-1, gb.shape[-2], gb.shape[-1])

    r_dv_a1 = ry[:, TARGET_ASK_VOL.start] - ps[:, STATE_ASK_VOL.start]
    g_dv_a1 = gy[:, TARGET_ASK_VOL.start] - ps[:, STATE_ASK_VOL.start]
    r_dv_b1 = ry[:, TARGET_BID_VOL.start] - ps[:, STATE_BID_VOL.start]
    g_dv_b1 = gy[:, TARGET_BID_VOL.start] - ps[:, STATE_BID_VOL.start]

    ks_map = {
        "dm": ks_distance(ry[:, TARGET_DM], gy[:, TARGET_DM]),
        "spread": ks_distance(ry[:, TARGET_SPREAD], gy[:, TARGET_SPREAD]),
        "dv_ask_1": ks_distance(r_dv_a1, g_dv_a1),
        "dv_bid_1": ks_distance(r_dv_b1, g_dv_b1),
        "v_ask_1": ks_distance(ry[:, TARGET_ASK_VOL.start], gy[:, TARGET_ASK_VOL.start]),
        "v_bid_1": ks_distance(ry[:, TARGET_BID_VOL.start], gy[:, TARGET_BID_VOL.start]),
        "n_trd": ks_distance(_raw_n_trd(ry[:, _FLOW_N_TRD]), _raw_n_trd(gy[:, _FLOW_N_TRD])),
        "signed_vol": ks_distance(_raw_signed_vol(ry[:, _FLOW_SIGNED_VOL]), _raw_signed_vol(gy[:, _FLOW_SIGNED_VOL])),
    }
    mean_ks = float(np.mean(list(ks_map.values())))

    p0_real = float(np.mean(ry[:, TARGET_DM] == 0.0))
    p0_gen = float(np.mean(gy[:, TARGET_DM] == 0.0))
    p0_gap = abs(p0_gen - p0_real)

    r_ret_64 = rb[:, :, TARGET_DM].sum(axis=1)
    g_ret_64 = gb[:, :, TARGET_DM].sum(axis=1)
    ks_ret = ks_distance(r_ret_64, g_ret_64)

    r_sp_end = rb[:, -1, TARGET_SPREAD]
    g_sp_end = gb[:, -1, TARGET_SPREAD]
    ks_sp = ks_distance(r_sp_end, g_sp_end)

    total = mean_ks + p0_gap + ks_ret + ks_sp
    return CheckpointScore(
        total=float(total),
        mean_one_step_ks=mean_ks,
        one_step_ks=ks_map,
        p_zero_real=p0_real,
        p_zero_gen=p0_gen,
        p_zero_gap=p0_gap,
        ks_64s_return=ks_ret,
        ks_64s_spread=ks_sp,
    )
