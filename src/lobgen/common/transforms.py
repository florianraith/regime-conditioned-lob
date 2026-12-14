"""GAN book state S (39), targets Y (45), transforms, dequantisation and valid-book projection.

Layout:
  - Book state S_t (39):
      [0]     spread = ask_price_1 - bid_price_1
      [1:10]  9 ask gaps  a^(k) - a^(k-1), k = 2..10
      [10:19] 9 bid gaps  b^(k-1) - b^(k), k = 2..10
      [19:29] 10 ask volumes v^{a,(1..10)}
      [29:39] 10 bid volumes v^{b,(1..10)}
  - Flow F_t (5): log1p(n_upd), log1p(n_trd), asinh(signed_vol), asinh(ofi_1), asinh(ofi_10)
  - Target / history step Y (45): [dm, S, F]
  - Context (8): rv_300, rv_600, sin_tod, cos_tod, dst, vx_level, vx_chg_300, vx_valid

Transforms (fitted strictly on training days of a split):
  - Volumes: capped at train 99th percentile per (side, level), square root, z-score
  - dm, spread, gaps, flows, context: z-score (with std < 1e-3 clamped to 1.0 so single-season
    dst never blows up, and spread/gaps with std < 0.05 clamped to 1.0 so near-constant FESX
    gaps stay in raw tick units instead of inflating dequantisation noise)
  - Dequantisation (training targets only; conditions are never dequantised):
      dm + U(-0.25, 0.25), spread & gaps + U(-0.5, 0.5), volumes + U(0, 1) before square root.

Projection (after every generated step):
  - dm to nearest 0.5 tick; spread and gaps to integers >= 1; volumes to integers >= 0 (level 1 >= 1)
  - Rebuild ask_1 and bid_1 from new mid and spread with ask_1 > bid_1; deeper prices from gaps
  - Flows log1p(n_upd) and log1p(n_trd) clamped to >= 0 when projecting full 45-d targets
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import sample_window_ns
from lobgen.common.context import CONTEXT_DIM, build_day_context, mid_change, mid_price
from lobgen.common.flows import flow_vector

L = cfg.LEVELS  # 10
N_GAPS = L - 1  # 9

# Layout of book state S (39)
STATE_SPREAD = 0
STATE_ASK_GAPS = slice(1, 1 + N_GAPS)  # 1:10
STATE_BID_GAPS = slice(1 + N_GAPS, 1 + 2 * N_GAPS)  # 10:19
STATE_PRICE_GAPS = slice(0, 1 + 2 * N_GAPS)  # 0:19 (spread + 9 ask gaps + 9 bid gaps)
STATE_ASK_VOL = slice(1 + 2 * N_GAPS, 1 + 2 * N_GAPS + L)  # 19:29
STATE_BID_VOL = slice(1 + 2 * N_GAPS + L, 1 + 2 * N_GAPS + 2 * L)  # 29:39
STATE_VOL = slice(1 + 2 * N_GAPS, 1 + 2 * N_GAPS + 2 * L)  # 19:39 (20 volumes)
STATE_DIM = 1 + 2 * N_GAPS + 2 * L  # 39

FLOW_DIM = 5

# Layout of target / history step Y = [dm, S, F] (45)
TARGET_DM = 0
TARGET_STATE = slice(1, 1 + STATE_DIM)  # 1:40
TARGET_FLOW = slice(1 + STATE_DIM, 1 + STATE_DIM + FLOW_DIM)  # 40:45
TARGET_DIM = 1 + STATE_DIM + FLOW_DIM  # 45

# Sub-slices inside Y (45)
TARGET_SPREAD = 1
TARGET_ASK_GAPS = slice(2, 2 + N_GAPS)  # 2:11
TARGET_BID_GAPS = slice(2 + N_GAPS, 2 + 2 * N_GAPS)  # 11:20
TARGET_PRICE_GAPS = slice(1, 1 + 1 + 2 * N_GAPS)  # 1:20
TARGET_ASK_VOL = slice(20, 20 + L)  # 20:30
TARGET_BID_VOL = slice(30, 30 + L)  # 30:40
TARGET_VOL = slice(20, 40)  # 20:40

TARGET_COL_NAMES: tuple[str, ...] = (
    "dm",
    "spread",
    *(f"ask_gap_{k}" for k in range(2, L + 1)),
    *(f"bid_gap_{k}" for k in range(2, L + 1)),
    *(f"ask_vol_{k}" for k in range(1, L + 1)),
    *(f"bid_vol_{k}" for k in range(1, L + 1)),
    "n_upd",
    "n_trd",
    "signed_vol",
    "ofi_1",
    "ofi_10",
)

STD_FLOOR = 1e-3
# Deeper FESX price gaps are 1 tick on >99.997% of steps (raw std ~ 0.0014-0.0056): dividing
# U(-0.5, 0.5) dequantisation noise by raw std blows those columns up, while scaling by dequantised
# std (sqrt(1/12)) makes 18 near-constant gap dims unit-variance noise and dilutes spread by ~2.3x.
# Clamping near-constant price/gap columns (std < 0.05) to 1.0 keeps them in raw tick units.
GAP_STD_FLOOR = 0.05

_ASK_PX_COLS = [f"ask_price_{k}" for k in range(1, L + 1)]
_BID_PX_COLS = [f"bid_price_{k}" for k in range(1, L + 1)]
_ASK_VOL_COLS = [f"ask_vol_{k}" for k in range(1, L + 1)]
_BID_VOL_COLS = [f"bid_vol_{k}" for k in range(1, L + 1)]


def extract_book_state(fesx: pd.DataFrame) -> np.ndarray:
    """Extract raw 39-d book state S_t from a snapshot DataFrame. No absolute price."""
    ap = fesx[_ASK_PX_COLS].to_numpy(dtype=np.float64)
    bp = fesx[_BID_PX_COLS].to_numpy(dtype=np.float64)
    av = fesx[_ASK_VOL_COLS].to_numpy(dtype=np.float64)
    bv = fesx[_BID_VOL_COLS].to_numpy(dtype=np.float64)

    spread = ap[:, 0:1] - bp[:, 0:1]
    ask_gaps = np.diff(ap, axis=1)
    bid_gaps = -np.diff(bp, axis=1)
    return np.concatenate([spread, ask_gaps, bid_gaps, av, bv], axis=1)


def extract_flow(fesx: pd.DataFrame) -> np.ndarray:
    """Extract raw 5-d order flow F_t from a snapshot DataFrame."""
    return flow_vector(
        fesx["n_upd"].to_numpy(),
        fesx["n_trd"].to_numpy(),
        fesx["signed_vol"].to_numpy(),
        fesx["ofi_1"].to_numpy(),
        fesx["ofi_10"].to_numpy(),
    ).astype(np.float64)


def extract_step_vectors(fesx: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (mid, dm, S, F) for every row of a snapshot DataFrame (float64)."""
    mid = mid_price(fesx)
    dm = mid_change(mid)
    state = extract_book_state(fesx)
    flow = extract_flow(fesx)
    return mid, dm, state, flow


def rebuild_book_prices(
    mid: np.ndarray,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild 10-level (ask_px, bid_px) in integer ticks from mid and valid discrete book state S.

    Requires parity consistency: 2 * mid and spread must share parity (always true for valid books
    and after `project_step`). Returns int64 arrays of shape (..., 10).
    """
    mid = np.asarray(mid, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    m2 = np.rint(2.0 * mid).astype(np.int64)
    spread = np.rint(state[..., STATE_SPREAD]).astype(np.int64)
    if np.any((m2 + spread) % 2 != 0):
        raise ValueError("parity mismatch between 2*mid and spread; project with prev_mid first")
    ask_1 = (m2 + spread) // 2
    bid_1 = (m2 - spread) // 2
    ask_gaps = np.rint(state[..., STATE_ASK_GAPS]).astype(np.int64)
    bid_gaps = np.rint(state[..., STATE_BID_GAPS]).astype(np.int64)

    ask_px = np.concatenate([ask_1[..., None], ask_1[..., None] + np.cumsum(ask_gaps, axis=-1)], axis=-1)
    bid_px = np.concatenate([bid_1[..., None], bid_1[..., None] - np.cumsum(bid_gaps, axis=-1)], axis=-1)
    return ask_px, bid_px


def dequantise_target(
    target: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dequantise raw 45-d target(s) Y = [dm, S, F] in raw units (before capping/sqrt/z-score).

    - dm         += U(-0.25, 0.25) ticks
    - spread/gap += U(-0.5, 0.5) ticks
    - volumes    += U(0, 1) contracts (applied before square root)
    - flows      unchanged

    Never call this on conditions.
    """
    out = np.array(target, dtype=np.float64, copy=True)
    if out.shape[-1] != TARGET_DIM:
        raise ValueError(f"expected last dim {TARGET_DIM}, got {out.shape[-1]}")
    lead = out.shape[:-1]
    out[..., TARGET_DM] += rng.uniform(-0.25, 0.25, size=lead)
    out[..., TARGET_PRICE_GAPS] += rng.uniform(-0.5, 0.5, size=(*lead, 1 + 2 * N_GAPS))
    out[..., TARGET_VOL] += rng.uniform(0.0, 1.0, size=(*lead, 2 * L))
    return out


# Flow columns inside F: log1p counts (n_upd, n_trd) and asinh signed integers (signed_vol, ofi_1, ofi_10).
_FLOW_LOG1P = slice(0, 2)
_FLOW_ASINH = slice(2, 5)


def dequantise_flow(flow: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Spread the integer flows over continuous intervals, like volumes and gaps.

    Counts get + U(0, 1) (undone by floor), signed integers get + U(-0.5, 0.5) (undone by rint).
    `flow` is the 5-d F in its stored log1p / asinh form; the result keeps that form.
    """
    f = np.asarray(flow, dtype=np.float64)
    out = np.empty_like(f)
    counts = np.rint(np.expm1(np.maximum(f[..., _FLOW_LOG1P], 0.0)))
    signed = np.rint(np.sinh(f[..., _FLOW_ASINH]))
    out[..., _FLOW_LOG1P] = np.log1p(counts + rng.uniform(0.0, 1.0, size=counts.shape))
    out[..., _FLOW_ASINH] = np.arcsinh(signed + rng.uniform(-0.5, 0.5, size=signed.shape))
    return out


def discretise_flow(flow: np.ndarray) -> np.ndarray:
    """Map generated continuous flows back to valid integers (inverse of `dequantise_flow`).

    Counts are floored at >= 0, signed values rounded. Consistency as in the real data:
    n_trd <= n_upd, and signed_vol = 0 when there is no trade.
    """
    f = np.asarray(flow, dtype=np.float64)
    out = np.empty_like(f)
    counts = np.floor(np.maximum(np.expm1(f[..., _FLOW_LOG1P]), 0.0))
    signed = np.rint(np.sinh(f[..., _FLOW_ASINH]))
    n_upd, n_trd = counts[..., 0], counts[..., 1]
    counts[..., 0] = np.maximum(n_upd, n_trd)
    signed[..., 0] = np.where(n_trd == 0, 0.0, signed[..., 0])
    out[..., _FLOW_LOG1P] = np.log1p(counts)
    out[..., _FLOW_ASINH] = np.arcsinh(signed)
    return out


@dataclass(frozen=True)
class ProjectionStats:
    """Diagnostics for `project_target` / `project_step` (projection and invalid-book rates)."""

    n_steps: int
    n_values_adjusted: int
    n_values_total: int
    n_invalid_books: int
    n_parity_adjusted: int

    @property
    def projection_rate(self) -> float:
        """Share of book entries (dm + 39 state entries) clamped or parity-adjusted."""
        return self.n_values_adjusted / max(self.n_values_total, 1)

    @property
    def invalid_book_rate(self) -> float:
        """Share of steps with any invalid book condition before projection."""
        return self.n_invalid_books / max(self.n_steps, 1)


def _signed_square(x: np.ndarray) -> np.ndarray:
    """Monotone inverse of sqrt on [0, inf) that preserves negative values for invalid detection."""
    return np.where(x >= 0.0, x * x, -(x * x))


def _safe_std(std: np.ndarray, floor: float = STD_FLOOR) -> np.ndarray:
    return np.where(std < floor, 1.0, std)


def project_target(
    target: np.ndarray,
    prev_mid: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None, ProjectionStats]:
    """Project raw continuous 45-d target(s) Y = [dm, S, F] to a valid discrete LOB step.

    Rules:
      - dm to nearest 0.5 tick
      - spread and gaps to integers >= 1
      - volumes to integers >= 0 (level 1 >= 1), using floor to match +U(0, 1) dequantisation
      - if `prev_mid` is given: rebuild ask_1, bid_1 from new mid and spread with ask_1 > bid_1;
        resolve any 0.5-tick parity mismatch symmetrically toward `prev_mid + dm_raw`, update dm
        for exact consistency, and build all 10 ask/bid price levels from gaps
      - flow counts log1p(n_upd), log1p(n_trd) clamped to >= 0

    Returns (projected_target, (ask_px, bid_px) or None, stats).
    """
    raw = np.asarray(target, dtype=np.float64)
    if raw.shape[-1] != TARGET_DIM:
        raise ValueError(f"expected last dim {TARGET_DIM}, got {raw.shape[-1]}")

    out = raw.copy()
    dm_raw = raw[..., TARGET_DM]
    spread_raw = raw[..., TARGET_SPREAD]
    ask_gaps_raw = raw[..., TARGET_ASK_GAPS]
    bid_gaps_raw = raw[..., TARGET_BID_GAPS]
    ask_vol_raw = raw[..., TARGET_ASK_VOL]
    bid_vol_raw = raw[..., TARGET_BID_VOL]

    # Discretise
    dm_proj = np.rint(dm_raw * 2.0) / 2.0
    spread_proj = np.maximum(np.rint(spread_raw), 1.0)
    ask_gaps_proj = np.maximum(np.rint(ask_gaps_raw), 1.0)
    bid_gaps_proj = np.maximum(np.rint(bid_gaps_raw), 1.0)

    # Volumes were dequantised by +U(0, 1), so floor is the unbiased discrete inverse.
    ask_vol_proj = np.floor(ask_vol_raw)
    bid_vol_proj = np.floor(bid_vol_raw)
    ask_vol_proj[..., 0] = np.maximum(ask_vol_proj[..., 0], 1.0)
    bid_vol_proj[..., 0] = np.maximum(bid_vol_proj[..., 0], 1.0)
    ask_vol_proj[..., 1:] = np.maximum(ask_vol_proj[..., 1:], 0.0)
    bid_vol_proj[..., 1:] = np.maximum(bid_vol_proj[..., 1:], 0.0)

    # Invalid / clamping diagnostics before projection
    bad_spread = spread_raw < 0.5
    bad_ask_gaps = ask_gaps_raw < 0.5
    bad_bid_gaps = bid_gaps_raw < 0.5
    bad_ask_vol_l1 = ask_vol_raw[..., 0:1] < 1.0
    bad_bid_vol_l1 = bid_vol_raw[..., 0:1] < 1.0
    bad_ask_vol_deep = ask_vol_raw[..., 1:] < 0.0
    bad_bid_vol_deep = bid_vol_raw[..., 1:] < 0.0

    bad_book = (
        bad_spread
        | bad_ask_gaps.any(axis=-1)
        | bad_bid_gaps.any(axis=-1)
        | bad_ask_vol_l1[..., 0]
        | bad_bid_vol_l1[..., 0]
        | bad_ask_vol_deep.any(axis=-1)
        | bad_bid_vol_deep.any(axis=-1)
    )
    n_adjusted = int(
        bad_spread.sum()
        + bad_ask_gaps.sum()
        + bad_bid_gaps.sum()
        + bad_ask_vol_l1.sum()
        + bad_bid_vol_l1.sum()
        + bad_ask_vol_deep.sum()
        + bad_bid_vol_deep.sum()
    )

    prices: tuple[np.ndarray, np.ndarray] | None = None
    n_parity = 0
    if prev_mid is not None:
        pm = np.asarray(prev_mid, dtype=np.float64)
        new_mid = pm + dm_proj
        m2 = np.rint(2.0 * new_mid).astype(np.int64)
        s = spread_proj.astype(np.int64)
        parity_bad = ((m2 + s) % 2) != 0
        n_parity = int(parity_bad.sum())
        n_adjusted += n_parity

        bid_1 = (m2 - s) // 2
        ask_1 = (m2 + s) // 2
        if n_parity > 0:
            raw_new_mid = pm + dm_raw
            bid_fix = np.rint(raw_new_mid - 0.5 * s).astype(np.int64)
            ask_fix = bid_fix + s
            bid_1 = np.where(parity_bad, bid_fix, bid_1)
            ask_1 = np.where(parity_bad, ask_fix, ask_1)
            dm_proj = np.where(parity_bad, 0.5 * (ask_1 + bid_1) - pm, dm_proj)

        ag = ask_gaps_proj.astype(np.int64)
        bg = bid_gaps_proj.astype(np.int64)
        ask_px = np.concatenate([ask_1[..., None], ask_1[..., None] + np.cumsum(ag, axis=-1)], axis=-1)
        bid_px = np.concatenate([bid_1[..., None], bid_1[..., None] - np.cumsum(bg, axis=-1)], axis=-1)
        prices = (ask_px, bid_px)

    out[..., TARGET_DM] = dm_proj
    out[..., TARGET_SPREAD] = spread_proj
    out[..., TARGET_ASK_GAPS] = ask_gaps_proj
    out[..., TARGET_BID_GAPS] = bid_gaps_proj
    out[..., TARGET_ASK_VOL] = ask_vol_proj
    out[..., TARGET_BID_VOL] = bid_vol_proj
    # Non-negative counts inside log1p(n_upd), log1p(n_trd)
    out[..., TARGET_FLOW.start : TARGET_FLOW.start + 2] = np.maximum(
        out[..., TARGET_FLOW.start : TARGET_FLOW.start + 2], 0.0
    )

    n_steps = int(np.prod(raw.shape[:-1])) if raw.ndim > 1 else 1
    stats = ProjectionStats(
        n_steps=n_steps,
        n_values_adjusted=n_adjusted,
        n_values_total=n_steps * (1 + STATE_DIM),
        n_invalid_books=int(bad_book.sum()),
        n_parity_adjusted=n_parity,
    )
    return out, prices, stats


def count_projection_adjustments(
    target: np.ndarray,
    prev_mid: np.ndarray | None = None,
) -> np.ndarray:
    """Count per-column out-of-domain clamps and parity fixes applied by `project_target`.

    Returns an int64 array of shape (45,) aligned with `TARGET_COL_NAMES`. Normal
    discretisation of valid continuous outputs is not counted; only domain violations
    (spread/gaps < 0.5, L1 volume < 1, deeper volume < 0, negative log-count flows,
    non-finite values, and mid/spread parity mismatches on `dm`) are tallied.
    """
    raw = np.asarray(target, dtype=np.float64)
    if raw.shape[-1] != TARGET_DIM:
        raise ValueError(f"expected last dim {TARGET_DIM}, got {raw.shape[-1]}")

    flat = raw.reshape(-1, TARGET_DIM)
    counts = np.zeros(TARGET_DIM, dtype=np.int64)

    dm_raw = flat[:, TARGET_DM]
    spread_raw = flat[:, TARGET_SPREAD]
    spread_proj = np.maximum(np.rint(spread_raw), 1.0)
    if prev_mid is not None:
        pm = np.asarray(prev_mid, dtype=np.float64).reshape(-1)
        dm_proj = np.rint(dm_raw * 2.0) / 2.0
        m2 = np.rint(2.0 * (pm + dm_proj)).astype(np.int64)
        s = spread_proj.astype(np.int64)
        parity_bad = ((m2 + s) % 2) != 0
        counts[TARGET_DM] = int(np.sum(parity_bad | ~np.isfinite(dm_raw)))
    else:
        counts[TARGET_DM] = int(np.sum(~np.isfinite(dm_raw)))

    counts[TARGET_SPREAD] = int(np.sum((spread_raw < 0.5) | ~np.isfinite(spread_raw)))
    counts[TARGET_ASK_GAPS] = np.sum((flat[:, TARGET_ASK_GAPS] < 0.5) | ~np.isfinite(flat[:, TARGET_ASK_GAPS]), axis=0)
    counts[TARGET_BID_GAPS] = np.sum((flat[:, TARGET_BID_GAPS] < 0.5) | ~np.isfinite(flat[:, TARGET_BID_GAPS]), axis=0)

    av = flat[:, TARGET_ASK_VOL]
    bv = flat[:, TARGET_BID_VOL]
    counts[TARGET_ASK_VOL.start] = int(np.sum((av[:, 0] < 1.0) | ~np.isfinite(av[:, 0])))
    counts[TARGET_ASK_VOL.start + 1 : TARGET_ASK_VOL.stop] = np.sum((av[:, 1:] < 0.0) | ~np.isfinite(av[:, 1:]), axis=0)
    counts[TARGET_BID_VOL.start] = int(np.sum((bv[:, 0] < 1.0) | ~np.isfinite(bv[:, 0])))
    counts[TARGET_BID_VOL.start + 1 : TARGET_BID_VOL.stop] = np.sum((bv[:, 1:] < 0.0) | ~np.isfinite(bv[:, 1:]), axis=0)

    f_counts = flat[:, TARGET_FLOW.start : TARGET_FLOW.start + 2]
    counts[TARGET_FLOW.start : TARGET_FLOW.start + 2] = np.sum((f_counts < 0.0) | ~np.isfinite(f_counts), axis=0)
    f_signed = flat[:, TARGET_FLOW.start + 2 : TARGET_FLOW.stop]
    counts[TARGET_FLOW.start + 2 : TARGET_FLOW.stop] = np.sum(~np.isfinite(f_signed), axis=0)
    return counts


class _Moments:
    """Numerically stable float64 accumulator for exact mean and std across batches."""

    def __init__(self, dim: int):
        self.dim = dim
        self.n = 0
        self.shift: np.ndarray | None = None
        self.s1 = np.zeros(dim, dtype=np.float64)
        self.s2 = np.zeros(dim, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64).reshape(-1, self.dim)
        if len(arr) == 0:
            return
        if self.shift is None:
            self.shift = arr.mean(axis=0)
        d = arr - self.shift
        self.s1 += d.sum(axis=0)
        self.s2 += (d * d).sum(axis=0)
        self.n += len(arr)

    def finalize(self, *, std_floor: float = STD_FLOOR) -> tuple[np.ndarray, np.ndarray]:
        if self.n == 0 or self.shift is None:
            raise ValueError("cannot finalize empty accumulator")
        delta = self.s1 / self.n
        mean = self.shift + delta
        var = np.maximum(self.s2 / self.n - delta * delta, 0.0)
        return mean, _safe_std(np.sqrt(var), floor=std_floor)


@dataclass(frozen=True)
class GANTransform:
    """Train-fitted transforms for GAN state S (39), flows F (5), mid change dm (1) and context (8).

    All parameters are fitted strictly on training days of one split and resolution.
    """

    res: str
    split: str
    train_days: tuple[str, ...]
    n_train_steps: int

    dm_mean: float
    dm_std: float
    gap_mean: np.ndarray  # (19,) spread + 9 ask gaps + 9 bid gaps
    gap_std: np.ndarray  # (19,)
    vol_cap: np.ndarray  # (20,) train 99th percentile per (side, level)
    vol_mean: np.ndarray  # (20,) mean of sqrt(capped_vol)
    vol_std: np.ndarray  # (20,) std of sqrt(capped_vol)
    flow_mean: np.ndarray  # (5,)
    flow_std: np.ndarray  # (5,)
    ctx_mean: np.ndarray  # (8,)
    ctx_std: np.ndarray  # (8,)
    # Flow fix: dequantise integer flows in training targets and discretise generated flows.
    # False reproduces runs from before the fix.
    discrete_flow: bool = False

    @classmethod
    def fit_arrays(
        cls,
        dm: np.ndarray,
        state: np.ndarray,
        flow: np.ndarray,
        ctx: np.ndarray,
        *,
        res: str = "2s",
        split: str = "custom",
        train_days: Iterable[str] = (),
    ) -> GANTransform:
        """Fit transform statistics on in-memory training arrays (useful for tests or custom splits)."""
        dm_arr = np.asarray(dm, dtype=np.float64).reshape(-1, 1)
        state_arr = np.asarray(state, dtype=np.float64).reshape(-1, STATE_DIM)
        flow_arr = np.asarray(flow, dtype=np.float64).reshape(-1, FLOW_DIM)
        ctx_arr = np.asarray(ctx, dtype=np.float64).reshape(-1, CONTEXT_DIM)
        if not (len(dm_arr) == len(state_arr) == len(flow_arr) == len(ctx_arr)):
            raise ValueError("training arrays must have identical first dimension")
        if len(dm_arr) == 0:
            raise ValueError("cannot fit transform on empty arrays")

        dm_m = _Moments(1)
        gap_m = _Moments(1 + 2 * N_GAPS)
        flow_m = _Moments(FLOW_DIM)
        ctx_m = _Moments(CONTEXT_DIM)
        dm_m.update(dm_arr)
        gap_m.update(state_arr[:, STATE_PRICE_GAPS])
        flow_m.update(flow_arr)
        ctx_m.update(ctx_arr)

        vols = state_arr[:, STATE_VOL]
        vol_cap = np.percentile(vols, 99.0, axis=0)
        vol_m = _Moments(2 * L)
        vol_m.update(np.sqrt(np.minimum(np.maximum(vols, 0.0), vol_cap)))

        dm_mean, dm_std = dm_m.finalize()
        gap_mean, gap_std = gap_m.finalize(std_floor=GAP_STD_FLOOR)
        vol_mean, vol_std = vol_m.finalize()
        flow_mean, flow_std = flow_m.finalize()
        ctx_mean, ctx_std = ctx_m.finalize()

        return cls(
            res=res,
            split=split,
            train_days=tuple(train_days),
            n_train_steps=len(dm_arr),
            dm_mean=float(dm_mean[0]),
            dm_std=float(dm_std[0]),
            gap_mean=gap_mean,
            gap_std=gap_std,
            vol_cap=vol_cap,
            vol_mean=vol_mean,
            vol_std=vol_std,
            flow_mean=flow_mean,
            flow_std=flow_std,
            ctx_mean=ctx_mean,
            ctx_std=ctx_std,
        )

    @classmethod
    def fit_days(cls, days: list[date], res: str, split: str = "custom") -> GANTransform:
        """Fit transform strictly on the sample window (07:30-15:00 UTC) of `days` (must be train days)."""
        if not days:
            raise ValueError("train days list is empty")
        if days != sorted(days) or len(set(days)) != len(days):
            raise ValueError("train days must be unique and in ascending date order")

        dm_m = _Moments(1)
        gap_m = _Moments(1 + 2 * N_GAPS)
        flow_m = _Moments(FLOW_DIM)
        ctx_m = _Moments(CONTEXT_DIM)
        vol_chunks: list[np.ndarray] = []

        for day in days:
            fesx = pd.read_parquet(cfg.snapshot_path("fesx", res, day))
            vx = pd.read_parquet(cfg.snapshot_path("vstoxx_ctx", res, day))
            _, dm, state, flow = extract_step_vectors(fesx)
            ctx = build_day_context(fesx, vx, day, res)

            s0, s1 = sample_window_ns(day)
            t_ns = fesx["t_ns"].to_numpy(dtype=np.int64)
            in_s = (t_ns > s0) & (t_ns <= s1)

            dm_m.update(dm[in_s])
            gap_m.update(state[in_s, STATE_PRICE_GAPS])
            flow_m.update(flow[in_s])
            ctx_m.update(ctx[in_s])
            vol_chunks.append(state[in_s, STATE_VOL].astype(np.int32))

        vols = np.concatenate(vol_chunks, axis=0)
        vol_cap = np.percentile(vols, 99.0, axis=0)

        vol_m = _Moments(2 * L)
        chunk_size = 200_000
        for start in range(0, len(vols), chunk_size):
            v = vols[start : start + chunk_size].astype(np.float64)
            vol_m.update(np.sqrt(np.minimum(np.maximum(v, 0.0), vol_cap)))

        dm_mean, dm_std = dm_m.finalize()
        gap_mean, gap_std = gap_m.finalize(std_floor=GAP_STD_FLOOR)
        vol_mean, vol_std = vol_m.finalize()
        flow_mean, flow_std = flow_m.finalize()
        ctx_mean, ctx_std = ctx_m.finalize()

        return cls(
            res=res,
            split=split,
            train_days=tuple(d.isoformat() for d in days),
            n_train_steps=dm_m.n,
            dm_mean=float(dm_mean[0]),
            dm_std=float(dm_std[0]),
            gap_mean=gap_mean,
            gap_std=gap_std,
            vol_cap=vol_cap,
            vol_mean=vol_mean,
            vol_std=vol_std,
            flow_mean=flow_mean,
            flow_std=flow_std,
            ctx_mean=ctx_mean,
            ctx_std=ctx_std,
        )

    @classmethod
    def fit_split(cls, split: str, res: str, universe: list[date] | None = None) -> GANTransform:
        """Fit transform strictly on the training days of `split` ('A', 'B0'..'B3', or 'C')."""
        days = cfg.available_days() if universe is None else universe
        train_days = cfg.split_days(split, days)["train"]
        return cls.fit_days(train_days, res=res, split=split)

    # --- Forward transforms (raw -> normalised float32) ---

    def transform_dm(self, dm: np.ndarray, *, dtype=np.float32) -> np.ndarray:
        return ((np.asarray(dm, dtype=np.float64) - self.dm_mean) / self.dm_std).astype(dtype)

    def transform_state(
        self,
        state: np.ndarray,
        *,
        vol_noise: np.ndarray | None = None,
        dtype=np.float32,
    ) -> np.ndarray:
        """Normalise 39-d book state S. `vol_noise` (U(0, 1)) is added after capping, before sqrt."""
        s = np.asarray(state, dtype=np.float64)
        out = np.empty(s.shape, dtype=np.float64)
        out[..., STATE_PRICE_GAPS] = (s[..., STATE_PRICE_GAPS] - self.gap_mean) / self.gap_std
        v = np.minimum(np.maximum(s[..., STATE_VOL], 0.0), self.vol_cap)
        if vol_noise is not None:
            v = v + vol_noise
        out[..., STATE_VOL] = (np.sqrt(v) - self.vol_mean) / self.vol_std
        return out.astype(dtype)

    def transform_flow(self, flow: np.ndarray, *, dtype=np.float32) -> np.ndarray:
        return ((np.asarray(flow, dtype=np.float64) - self.flow_mean) / self.flow_std).astype(dtype)

    def transform_context(self, ctx: np.ndarray, *, dtype=np.float32) -> np.ndarray:
        return ((np.asarray(ctx, dtype=np.float64) - self.ctx_mean) / self.ctx_std).astype(dtype)

    def transform_target(
        self,
        target: np.ndarray,
        *,
        dequantise: bool = False,
        rng: np.random.Generator | None = None,
        dtype=np.float32,
    ) -> np.ndarray:
        """Transform raw 45-d target [dm, S, F].

        When `dequantise=True`, adds uniform dequantisation noise before scaling/sqrt:
          dm + U(-0.25, 0.25), spread & gaps + U(-0.5, 0.5), volumes capped at p99 then + U(0, 1),
          and with `discrete_flow` the flows via `dequantise_flow`.
        """
        raw = np.asarray(target, dtype=np.float64)
        if raw.shape[-1] != TARGET_DIM:
            raise ValueError(f"expected last dim {TARGET_DIM}, got {raw.shape[-1]}")

        lead = raw.shape[:-1]
        dm = raw[..., TARGET_DM]
        state = raw[..., TARGET_STATE]
        flow = raw[..., TARGET_FLOW]

        vol_noise = None
        if dequantise:
            if rng is None:
                raise ValueError("rng is required when dequantise=True")
            dm = dm + rng.uniform(-0.25, 0.25, size=lead)
            state = state.copy()
            state[..., STATE_PRICE_GAPS] += rng.uniform(-0.5, 0.5, size=(*lead, 1 + 2 * N_GAPS))
            vol_noise = rng.uniform(0.0, 1.0, size=(*lead, 2 * L))
            if self.discrete_flow:
                flow = dequantise_flow(flow, rng)

        out = np.empty(raw.shape, dtype=dtype)
        out[..., TARGET_DM] = self.transform_dm(dm, dtype=dtype)
        out[..., TARGET_STATE] = self.transform_state(state, vol_noise=vol_noise, dtype=dtype)
        out[..., TARGET_FLOW] = self.transform_flow(flow, dtype=dtype)
        return out

    # --- Inverse transforms (normalised -> raw float64) ---

    def inverse_dm(self, dm_z: np.ndarray) -> np.ndarray:
        return np.asarray(dm_z, dtype=np.float64) * self.dm_std + self.dm_mean

    def inverse_state(self, state_z: np.ndarray) -> np.ndarray:
        z = np.asarray(state_z, dtype=np.float64)
        out = np.empty(z.shape, dtype=np.float64)
        out[..., STATE_PRICE_GAPS] = z[..., STATE_PRICE_GAPS] * self.gap_std + self.gap_mean
        v_sqrt = z[..., STATE_VOL] * self.vol_std + self.vol_mean
        out[..., STATE_VOL] = _signed_square(v_sqrt)
        return out

    def inverse_flow(self, flow_z: np.ndarray) -> np.ndarray:
        return np.asarray(flow_z, dtype=np.float64) * self.flow_std + self.flow_mean

    def inverse_context(self, ctx_z: np.ndarray) -> np.ndarray:
        return np.asarray(ctx_z, dtype=np.float64) * self.ctx_std + self.ctx_mean

    def inverse_target(self, target_z: np.ndarray) -> np.ndarray:
        z = np.asarray(target_z, dtype=np.float64)
        if z.shape[-1] != TARGET_DIM:
            raise ValueError(f"expected last dim {TARGET_DIM}, got {z.shape[-1]}")
        out = np.empty(z.shape, dtype=np.float64)
        out[..., TARGET_DM] = self.inverse_dm(z[..., TARGET_DM])
        out[..., TARGET_STATE] = self.inverse_state(z[..., TARGET_STATE])
        out[..., TARGET_FLOW] = self.inverse_flow(z[..., TARGET_FLOW])
        return out

    # --- Serialisation ---

    def to_dict(self) -> dict:
        return {
            "res": self.res,
            "split": self.split,
            "train_days": list(self.train_days),
            "n_train_steps": self.n_train_steps,
            "dm_mean": self.dm_mean,
            "dm_std": self.dm_std,
            "gap_mean": self.gap_mean.tolist(),
            "gap_std": self.gap_std.tolist(),
            "vol_cap": self.vol_cap.tolist(),
            "vol_mean": self.vol_mean.tolist(),
            "vol_std": self.vol_std.tolist(),
            "flow_mean": self.flow_mean.tolist(),
            "flow_std": self.flow_std.tolist(),
            "ctx_mean": self.ctx_mean.tolist(),
            "ctx_std": self.ctx_std.tolist(),
            "discrete_flow": self.discrete_flow,
        }

    @classmethod
    def from_dict(cls, d: dict) -> GANTransform:
        return cls(
            res=d["res"],
            split=d["split"],
            train_days=tuple(d["train_days"]),
            n_train_steps=int(d["n_train_steps"]),
            dm_mean=float(d["dm_mean"]),
            dm_std=float(d["dm_std"]),
            gap_mean=np.asarray(d["gap_mean"], dtype=np.float64),
            gap_std=np.asarray(d["gap_std"], dtype=np.float64),
            vol_cap=np.asarray(d["vol_cap"], dtype=np.float64),
            vol_mean=np.asarray(d["vol_mean"], dtype=np.float64),
            vol_std=np.asarray(d["vol_std"], dtype=np.float64),
            flow_mean=np.asarray(d["flow_mean"], dtype=np.float64),
            flow_std=np.asarray(d["flow_std"], dtype=np.float64),
            ctx_mean=np.asarray(d["ctx_mean"], dtype=np.float64),
            ctx_std=np.asarray(d["ctx_std"], dtype=np.float64),
            discrete_flow=bool(d.get("discrete_flow", False)),
        )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return p

    @classmethod
    def load(cls, path: Path | str) -> GANTransform:
        return cls.from_dict(json.loads(Path(path).read_text()))
