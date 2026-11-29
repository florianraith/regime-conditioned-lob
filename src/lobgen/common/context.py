"""Past-only slow context features per grid step (shared by GAN and DiffLOB).

8 features per step (GAN guide §4.4 & §5):
  0: rv_300      realized volatility of mid over the last 300 s, sqrt(sum dm^2)
  1: rv_600      realized volatility of mid over the last 600 s, sqrt(sum dm^2)
  2: sin_tod     sin(2 * pi * tod), tod = UTC fraction of day in [0, 1)
  3: cos_tod     cos(2 * pi * tod)
  4: dst         1.0 from cfg.DST_START (2025-03-31), else 0.0
  5: vx_level    VSTOXX mid in index points (forward filled on expiry afternoons)
  6: vx_chg_300  VSTOXX mid change over the last 300 s
  7: vx_valid    1.0 when VSTOXX quote is live, 0.0 when forward filled

Every feature at step t depends exclusively on information at or before step t (zero look-ahead).
"""

from datetime import date

import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS

CONTEXT_NAMES = (
    "rv_300",
    "rv_600",
    "sin_tod",
    "cos_tod",
    "dst",
    "vx_level",
    "vx_chg_300",
    "vx_valid",
)
CONTEXT_DIM = len(CONTEXT_NAMES)

RV_WINDOWS_S = (300, 600)
VX_CHG_WINDOW_S = 300
DAY_NS = 86_400 * NS


def mid_price(fesx: pd.DataFrame) -> np.ndarray:
    """Mid-price in ticks per snapshot step: 0.5 * (ask_price_1 + bid_price_1), float64."""
    ap1 = fesx["ask_price_1"].to_numpy(dtype=np.float64)
    bp1 = fesx["bid_price_1"].to_numpy(dtype=np.float64)
    return 0.5 * (ap1 + bp1)


def mid_change(mid: np.ndarray) -> np.ndarray:
    """One-step mid change dm[t] = mid[t] - mid[t - 1] in ticks, with dm[0] = 0."""
    mid = np.asarray(mid, dtype=np.float64)
    dm = np.zeros_like(mid)
    if len(mid) > 1:
        dm[1:] = np.diff(mid)
    return dm


def realized_vol(dm: np.ndarray, window_steps: int) -> np.ndarray:
    """Trailing realized volatility sqrt(sum_{i=t-k+1}^{t} dm[i]^2) over `window_steps`.

    Strictly causal: step t uses only indices <= t. For t < window_steps - 1, sums from 0..t.
    """
    if window_steps < 1:
        raise ValueError(f"window_steps must be >= 1, got {window_steps}")
    dm = np.asarray(dm, dtype=np.float64)
    if dm.size == 0:
        return np.empty(0, dtype=np.float64)
    cs = np.cumsum(dm * dm, dtype=np.float64)
    win = cs.copy()
    if len(cs) > window_steps:
        win[window_steps:] = cs[window_steps:] - cs[:-window_steps]
    return np.sqrt(np.maximum(win, 0.0))


def time_of_day_features(t_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sin(2*pi*tod) and cos(2*pi*tod) where tod is UTC fraction of the 24 h day in [0, 1)."""
    tod = (np.asarray(t_ns, dtype=np.int64) % DAY_NS) / float(DAY_NS)
    angle = 2.0 * np.pi * tod
    return np.sin(angle), np.cos(angle)


def lagged_change(values: np.ndarray, lag_steps: int) -> np.ndarray:
    """Strictly causal change values[t] - values[max(t - lag_steps, 0)]."""
    if lag_steps < 1:
        raise ValueError(f"lag_steps must be >= 1, got {lag_steps}")
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return np.empty(0, dtype=np.float64)
    idx = np.maximum(np.arange(len(x)) - lag_steps, 0)
    return x - x[idx]


def build_day_context(
    fesx: pd.DataFrame,
    vstoxx: pd.DataFrame,
    day: date,
    res: str,
) -> np.ndarray:
    """Compute the 8 past-only context features aligned to `fesx` on one day.

    Returns float32 array of shape (len(fesx), 8). Both frames must share the exact same t_ns grid.
    """
    t_fesx = fesx["t_ns"].to_numpy(dtype=np.int64)
    t_vx = vstoxx["t_ns"].to_numpy(dtype=np.int64)
    if len(t_fesx) != len(t_vx) or not np.array_equal(t_fesx, t_vx):
        raise ValueError(f"{day} {res}: fesx and vstoxx_ctx grids do not match")

    dt = cfg.step_s(res)
    k_300 = int(round(RV_WINDOWS_S[0] / dt))
    k_600 = int(round(RV_WINDOWS_S[1] / dt))
    k_vx = int(round(VX_CHG_WINDOW_S / dt))

    dm = mid_change(mid_price(fesx))
    rv_300 = realized_vol(dm, k_300)
    rv_600 = realized_vol(dm, k_600)
    sin_tod, cos_tod = time_of_day_features(t_fesx)
    dst = np.full(len(t_fesx), 1.0 if day >= cfg.DST_START else 0.0, dtype=np.float64)

    vx_mid = vstoxx["vx_mid"].to_numpy(dtype=np.float64)
    if np.isnan(vx_mid).any():
        # Forward-fill any leading gaps only from earlier points; should not occur in sample window.
        vx_mid = pd.Series(vx_mid).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    vx_chg_300 = lagged_change(vx_mid, k_vx)
    vx_valid = vstoxx["vx_valid"].to_numpy(dtype=np.float64)

    out = np.column_stack([rv_300, rv_600, sin_tod, cos_tod, dst, vx_mid, vx_chg_300, vx_valid])
    return out.astype(np.float32)
