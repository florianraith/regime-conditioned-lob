"""Market-order injection into limit order book states for counterfactual impact rollouts.

Given a real start book at time t, `inject_order_single` and `inject_starts` walk a buy (+1) or
sell (-1) market order of size q lots through up to 10 opposite-side price levels, shift cleared
levels inward, refill new level 10 one tick further out with the training median level-10 volume,
recompute mid-price and relative book state S, optionally update the 5 flow features F in raw
units, and write the updated state back into `RolloutStarts` for twin CRN rollouts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS, sample_window_ns
from lobgen.common.context import DAY_NS
from lobgen.common.transforms import (
    GANTransform,
    L,
    STATE_ASK_VOL,
    STATE_BID_VOL,
    STATE_SPREAD,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_STATE,
    extract_step_vectors,
    project_target,
    rebuild_book_prices,
)
from lobgen.lobgan.dataset import DayArrays
from lobgen.lobgan.simulate import RolloutStarts

logger = logging.getLogger(__name__)

# Standard horizons (seconds and 2 s grid steps) and order sizes for market-impact experiments.
IMPACT_HORIZONS_S: tuple[int, ...] = (0, 2, 6, 10, 30, 60)
IMPACT_HORIZON_STEPS_2S: tuple[int, ...] = (0, 1, 3, 5, 15, 30)
SIM_ORDER_SIZES: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100, 200, 500)

# Real signed-volume size buckets: (label, inclusive min, inclusive max or None for open upper end).
EMPIRICAL_SIZE_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1", 1, 1),
    ("2-4", 2, 4),
    ("5-9", 5, 9),
    ("10-24", 10, 24),
    ("25-49", 25, 49),
    ("50-99", 50, 99),
    ("100-249", 100, 249),
    ("250+", 250, None),
)

# Buckets at or above 100 lots or with fewer than 200 real events are marked as extrapolation.
EXTRAPOLATION_MIN_Q = 100
MIN_VALIDATED_REAL_EVENTS = 200

# Intraday wall-clock windows in Frankfurt local time (CET in winter, CEST from DST_START).
TOD_BUCKETS_LOCAL: tuple[tuple[str, float, float], ...] = (
    ("Open (09:00-10:00)", 9.0, 10.0),
    ("Midday (11:00-14:00)", 11.0, 14.0),
    ("US-open (15:30-16:30)", 15.5, 16.5),
)

_QUANTILE_GRID = np.linspace(0.0, 100.0, 2001, dtype=np.float64)


def bucket_label_for_size(q: float) -> str:
    """Return the empirical size-bucket label containing positive order size `q`."""
    for label, lo, hi in EMPIRICAL_SIZE_BUCKETS:
        if q >= lo and (hi is None or q <= hi):
            return label
    return EMPIRICAL_SIZE_BUCKETS[-1][0]


def local_hours_frankfurt(t_ns: np.ndarray, dst_flags: np.ndarray) -> np.ndarray:
    """Convert UTC nanosecond timestamps to Frankfurt local wall-clock hours in [0, 24)."""
    utc_hours = ((np.asarray(t_ns, dtype=np.int64) % DAY_NS) / float(NS)) / 3600.0
    offset = np.where(np.asarray(dst_flags) >= 0.5, 2.0, 1.0)
    return utc_hours + offset


def tod_bucket_labels(local_hours: np.ndarray) -> np.ndarray:
    """Assign each timestamp's Frankfurt local hour to Open / Midday / US-open / Other."""
    hrs = np.asarray(local_hours, dtype=np.float64)
    labels = np.full(len(hrs), "Other", dtype=object)
    for name, lo, hi in TOD_BUCKETS_LOCAL:
        mask = (hrs >= lo) & (hrs < hi)
        labels[mask] = name
    return labels


@dataclass(frozen=True)
class TrainBookReference:
    """Train-only book and flow distribution reference for L10 refill and out-of-range checks."""

    res: str
    split: str
    train_days: tuple[str, ...]
    n_train_steps: int
    ask_vol_10_median: float
    bid_vol_10_median: float
    spread_quantiles: np.ndarray  # (2001,) on _QUANTILE_GRID
    ask_vol_1_quantiles: np.ndarray  # (2001,)
    bid_vol_1_quantiles: np.ndarray  # (2001,)
    abs_signed_vol_quantiles: np.ndarray  # (2001,)
    abs_ofi_10_quantiles: np.ndarray  # (2001,)

    def refill_vol(self, side: int) -> float:
        """Training median level-10 volume on the side consumed by an order of `side` (+1 buy, -1 sell)."""
        if side == 1:
            return self.ask_vol_10_median
        if side == -1:
            return self.bid_vol_10_median
        raise ValueError(f"side must be +1 or -1, got {side}")

    def percentile_of(self, metric: str, values: np.ndarray) -> np.ndarray:
        """Empirical lower-tail training percentile 100 * P(train < x) in [0, 100].

        Using strict `<` avoids inflating discrete point-masses at the minimum (e.g., 1-tick spread
        covering ~98% of training steps reports 0%, jumping to ~98%+ only once widened to >=2 ticks).
        """
        grid = self._grid_for(metric)
        vals = np.asarray(values, dtype=np.float64)
        idx = np.searchsorted(grid, vals, side="left")
        pct = np.clip((idx / float(len(grid))) * 100.0, 0.0, 100.0)
        return pct

    def train_quantile(self, metric: str, q_pct: float) -> float:
        grid = self._grid_for(metric)
        return float(np.interp(q_pct, _QUANTILE_GRID, grid))

    def _grid_for(self, metric: str) -> np.ndarray:
        mapping = {
            "spread": self.spread_quantiles,
            "ask_vol_1": self.ask_vol_1_quantiles,
            "bid_vol_1": self.bid_vol_1_quantiles,
            "abs_signed_vol": self.abs_signed_vol_quantiles,
            "abs_ofi_10": self.abs_ofi_10_quantiles,
        }
        if metric not in mapping:
            raise ValueError(f"unknown reference metric {metric!r}; expected one of {tuple(mapping)}")
        return mapping[metric]

    @classmethod
    def from_arrays(
        cls,
        raw_steps: np.ndarray,
        *,
        res: str = "2s",
        split: str = "custom",
        train_days: Iterable[str] = (),
    ) -> TrainBookReference:
        """Fit reference quantiles from in-memory raw 45-d training steps [dm, S, F]."""
        arr = np.asarray(raw_steps, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != TARGET_DIM:
            raise ValueError(f"expected raw_steps of shape (N, {TARGET_DIM}), got {arr.shape}")
        if len(arr) == 0:
            raise ValueError("cannot fit TrainBookReference on empty array")

        spread = arr[:, TARGET_SPREAD]
        ask_v1 = arr[:, TARGET_ASK_VOL.start]
        bid_v1 = arr[:, TARGET_BID_VOL.start]
        ask_v10 = arr[:, TARGET_ASK_VOL.stop - 1]
        bid_v10 = arr[:, TARGET_BID_VOL.stop - 1]
        abs_sv = np.abs(np.sinh(arr[:, TARGET_FLOW.start + 2]))
        abs_ofi10 = np.abs(np.sinh(arr[:, TARGET_FLOW.start + 4]))

        return cls(
            res=res,
            split=split,
            train_days=tuple(train_days),
            n_train_steps=len(arr),
            ask_vol_10_median=float(np.median(ask_v10)),
            bid_vol_10_median=float(np.median(bid_v10)),
            spread_quantiles=np.percentile(spread, _QUANTILE_GRID),
            ask_vol_1_quantiles=np.percentile(ask_v1, _QUANTILE_GRID),
            bid_vol_1_quantiles=np.percentile(bid_v1, _QUANTILE_GRID),
            abs_signed_vol_quantiles=np.percentile(abs_sv, _QUANTILE_GRID),
            abs_ofi_10_quantiles=np.percentile(abs_ofi10, _QUANTILE_GRID),
        )

    @classmethod
    def fit_days(cls, days: list[date], res: str = "2s", split: str = "custom") -> TrainBookReference:
        """Fit strictly on the 07:30-15:00 UTC sample window of the given training days."""
        if not days:
            raise ValueError("train days list is empty")
        if days != sorted(days) or len(set(days)) != len(days):
            raise ValueError("train days must be unique and in ascending date order")

        spreads, av1s, bv1s, av10s, bv10s, svs, ofi10s = [], [], [], [], [], [], []
        for day in days:
            fesx = pd.read_parquet(cfg.snapshot_path("fesx", res, day))
            s0, s1 = sample_window_ns(day)
            t_ns = fesx["t_ns"].to_numpy(dtype=np.int64)
            in_s = (t_ns > s0) & (t_ns <= s1)
            sub = fesx.loc[in_s]
            spreads.append((sub["ask_price_1"].to_numpy(dtype=np.float64) - sub["bid_price_1"].to_numpy(dtype=np.float64)))
            av1s.append(sub["ask_vol_1"].to_numpy(dtype=np.float64))
            bv1s.append(sub["bid_vol_1"].to_numpy(dtype=np.float64))
            av10s.append(sub[f"ask_vol_{L}"].to_numpy(dtype=np.float64))
            bv10s.append(sub[f"bid_vol_{L}"].to_numpy(dtype=np.float64))
            svs.append(np.abs(sub["signed_vol"].to_numpy(dtype=np.float64)))
            ofi10s.append(np.abs(sub["ofi_10"].to_numpy(dtype=np.float64)))

        spread = np.concatenate(spreads)
        ask_v1 = np.concatenate(av1s)
        bid_v1 = np.concatenate(bv1s)
        ask_v10 = np.concatenate(av10s)
        bid_v10 = np.concatenate(bv10s)
        abs_sv = np.concatenate(svs)
        abs_ofi10 = np.concatenate(ofi10s)

        return cls(
            res=res,
            split=split,
            train_days=tuple(d.isoformat() for d in days),
            n_train_steps=int(len(spread)),
            ask_vol_10_median=float(np.median(ask_v10)),
            bid_vol_10_median=float(np.median(bid_v10)),
            spread_quantiles=np.percentile(spread, _QUANTILE_GRID),
            ask_vol_1_quantiles=np.percentile(ask_v1, _QUANTILE_GRID),
            bid_vol_1_quantiles=np.percentile(bid_v1, _QUANTILE_GRID),
            abs_signed_vol_quantiles=np.percentile(abs_sv, _QUANTILE_GRID),
            abs_ofi_10_quantiles=np.percentile(abs_ofi10, _QUANTILE_GRID),
        )

    @classmethod
    def fit_split(cls, split: str = "A", res: str = "2s", universe: list[date] | None = None) -> TrainBookReference:
        days = cfg.available_days() if universe is None else universe
        train_days = cfg.split_days(split, days)["train"]
        return cls.fit_days(train_days, res=res, split=split)

    def to_dict(self) -> dict[str, Any]:
        return {
            "res": self.res,
            "split": self.split,
            "train_days": list(self.train_days),
            "n_train_steps": self.n_train_steps,
            "ask_vol_10_median": self.ask_vol_10_median,
            "bid_vol_10_median": self.bid_vol_10_median,
            "spread_quantiles": self.spread_quantiles.tolist(),
            "ask_vol_1_quantiles": self.ask_vol_1_quantiles.tolist(),
            "bid_vol_1_quantiles": self.bid_vol_1_quantiles.tolist(),
            "abs_signed_vol_quantiles": self.abs_signed_vol_quantiles.tolist(),
            "abs_ofi_10_quantiles": self.abs_ofi_10_quantiles.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainBookReference:
        return cls(
            res=str(d["res"]),
            split=str(d["split"]),
            train_days=tuple(d["train_days"]),
            n_train_steps=int(d["n_train_steps"]),
            ask_vol_10_median=float(d["ask_vol_10_median"]),
            bid_vol_10_median=float(d["bid_vol_10_median"]),
            spread_quantiles=np.asarray(d["spread_quantiles"], dtype=np.float64),
            ask_vol_1_quantiles=np.asarray(d["ask_vol_1_quantiles"], dtype=np.float64),
            bid_vol_1_quantiles=np.asarray(d["bid_vol_1_quantiles"], dtype=np.float64),
            abs_signed_vol_quantiles=np.asarray(d["abs_signed_vol_quantiles"], dtype=np.float64),
            abs_ofi_10_quantiles=np.asarray(d["abs_ofi_10_quantiles"], dtype=np.float64),
        )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return p

    @classmethod
    def load(cls, path: Path | str) -> TrainBookReference:
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class SingleInjectionResult:
    """Result of walking one market order into a single book state."""

    new_mid: float
    delta_mid: float  # new_mid - old_mid (signed in price units)
    impact_0: float  # side * (new_mid - old_mid) >= 0 (immediate mechanical impact in ticks)
    vwap_exec_price: float  # volume-weighted average fill price in ticks
    exec_cost_ticks: float  # side * (vwap_exec_price - old_mid), mechanical slippage per lot
    raw_step_new: np.ndarray  # (45,) float64 [dm + delta_mid, S_new, F_new]
    q_requested: int
    q_filled: int
    capped: bool
    levels_hit: int
    levels_cleared: int
    vol_taken_l1: int
    opp_l1_vol_before: int
    opp_depth_l5_before: int


def inject_order_single(
    mid: float,
    raw_step: np.ndarray,
    side: int,
    q: int | float,
    *,
    fill_l10_vol: float,
    book_only: bool = False,
) -> SingleInjectionResult:
    """Walk a buy (+1) or sell (-1) market order of `q` lots into one raw LOB step `[dm, S, F]`.

    Walking consumes levels 1..10 on the opposite side. Whenever level 1 is emptied, levels 2..10
    shift inward and level 10 is refilled one tick further out with `fill_l10_vol`. Consumption is
    capped at what the 10 original visible levels hold so synthetic refill levels are never eaten.
    When `book_only=True`, the book state S and mid-price move are updated while flow F is left
    untouched to isolate book-state conditioning from flow conditioning.
    """
    if side not in (1, -1):
        raise ValueError(f"side must be +1 (buy) or -1 (sell), got {side}")
    q_req = int(round(float(q)))
    if q_req < 0:
        raise ValueError(f"order size q must be >= 0, got {q}")

    step = np.asarray(raw_step, dtype=np.float64)
    if step.shape != (TARGET_DIM,):
        raise ValueError(f"expected raw_step of shape ({TARGET_DIM},), got {step.shape}")

    dm_old = float(step[TARGET_DM])
    state_old = step[TARGET_STATE]
    flow_old = step[TARGET_FLOW].copy()

    ask_px, bid_px = rebuild_book_prices(float(mid), state_old)
    ask_px = ask_px.astype(np.int64, copy=True)
    bid_px = bid_px.astype(np.int64, copy=True)
    ask_vol = np.maximum(np.rint(state_old[STATE_ASK_VOL]).astype(np.int64), 0)
    bid_vol = np.maximum(np.rint(state_old[STATE_BID_VOL]).astype(np.int64), 0)

    old_mid = 0.5 * (float(ask_px[0]) + float(bid_px[0]))
    refill_vol = max(1, int(round(float(fill_l10_vol))))

    # Operate on the opposite side: asks for a buy (+1), bids for a sell (-1).
    if side == 1:
        opp_px, opp_vol = ask_px, ask_vol
        refill_step = 1
    else:
        opp_px, opp_vol = bid_px, bid_vol
        refill_step = -1

    opp_l1_before = int(opp_vol[0])
    opp_depth_l5_before = int(opp_vol[:5].sum())

    if q_req == 0:
        return SingleInjectionResult(
            new_mid=old_mid,
            delta_mid=0.0,
            impact_0=0.0,
            vwap_exec_price=float(opp_px[0]),
            exec_cost_ticks=float(side * (float(opp_px[0]) - old_mid)),
            raw_step_new=step.copy(),
            q_requested=0,
            q_filled=0,
            capped=False,
            levels_hit=0,
            levels_cleared=0,
            vol_taken_l1=0,
            opp_l1_vol_before=opp_l1_before,
            opp_depth_l5_before=opp_depth_l5_before,
        )

    q_left = q_req
    q_filled = 0
    notional = 0.0
    levels_hit = 0
    levels_cleared = 0
    vol_taken_l1 = 0

    # Walk at most the L original levels so synthetic L10 refills are never consumed.
    while q_left > 0 and levels_cleared < L:
        avail = int(opp_vol[0])
        px_cur = float(opp_px[0])
        take = min(q_left, avail)
        if take > 0:
            if levels_cleared == 0:
                vol_taken_l1 = take
            q_filled += take
            q_left -= take
            notional += take * px_cur
            levels_hit += 1

        if take < avail:
            opp_vol[0] = avail - take
            break

        # Level 1 is exhausted: shift levels 2..L inward and append synthetic L10 one tick outward.
        levels_cleared += 1
        opp_px[:-1] = opp_px[1:]
        opp_vol[:-1] = opp_vol[1:]
        opp_px[-1] = opp_px[-2] + refill_step
        opp_vol[-1] = refill_vol

    capped = q_left > 0

    new_mid = 0.5 * (float(ask_px[0]) + float(bid_px[0]))
    delta_mid = new_mid - old_mid
    impact_0 = float(side * delta_mid)
    vwap = notional / q_filled if q_filled > 0 else float(opp_px[0])
    exec_cost = float(side * (vwap - old_mid))

    new_spread = float(ask_px[0] - bid_px[0])
    new_ask_gaps = np.diff(ask_px).astype(np.float64)
    new_bid_gaps = (-np.diff(bid_px)).astype(np.float64)
    state_new = np.concatenate(
        [
            np.array([new_spread], dtype=np.float64),
            new_ask_gaps,
            new_bid_gaps,
            ask_vol.astype(np.float64),
            bid_vol.astype(np.float64),
        ]
    )

    if book_only:
        flow_new = flow_old
    else:
        # Update flow inputs in raw units, preserving n_upd >= n_trd and OFI sign convention
        # (ask consumption -> positive OFI; bid consumption -> negative OFI).
        n_upd_raw = max(0.0, float(np.expm1(max(flow_old[0], 0.0))))
        n_trd_raw = max(0.0, float(np.expm1(max(flow_old[1], 0.0))))
        sv_raw = float(np.sinh(flow_old[2]))
        ofi1_raw = float(np.sinh(flow_old[3]))
        ofi10_raw = float(np.sinh(flow_old[4]))

        n_trd_new = n_trd_raw + float(levels_hit)
        n_upd_new = max(n_upd_raw + 1.0, n_trd_new)
        sv_new = sv_raw + float(side * q_filled)
        ofi1_new = ofi1_raw + float(side * vol_taken_l1)
        ofi10_new = ofi10_raw + float(side * q_filled)

        flow_new = np.array(
            [
                np.log1p(n_upd_new),
                np.log1p(n_trd_new),
                np.arcsinh(sv_new),
                np.arcsinh(ofi1_new),
                np.arcsinh(ofi10_new),
            ],
            dtype=np.float64,
        )

    raw_step_new = np.concatenate([np.array([dm_old + delta_mid], dtype=np.float64), state_new, flow_new])

    return SingleInjectionResult(
        new_mid=new_mid,
        delta_mid=delta_mid,
        impact_0=impact_0,
        vwap_exec_price=vwap,
        exec_cost_ticks=exec_cost,
        raw_step_new=raw_step_new,
        q_requested=q_req,
        q_filled=q_filled,
        capped=capped,
        levels_hit=levels_hit,
        levels_cleared=levels_cleared,
        vol_taken_l1=vol_taken_l1,
        opp_l1_vol_before=opp_l1_before,
        opp_depth_l5_before=opp_depth_l5_before,
    )


def extract_start_raw_steps(starts: RolloutStarts, day_arrays: list[DayArrays]) -> np.ndarray:
    """Gather exact unclipped raw 45-d step vectors `[dm, S, F]` at each start index `t`."""
    m = len(starts.init_mid)
    out = np.empty((m, TARGET_DIM), dtype=np.float64)
    for i in range(m):
        di = int(starts.day_indices[i])
        t = int(starts.start_t[i])
        out[i] = day_arrays[di].raw_step[t]
    return out


def summarize_oor(
    raw_step_new: np.ndarray,
    side: int,
    capped: np.ndarray,
    train_ref: TrainBookReference,
) -> dict[str, Any]:
    """Compute training-percentile out-of-range diagnostics for injected books and flows."""
    spread = raw_step_new[:, TARGET_SPREAD]
    l1_metric = "ask_vol_1" if side == 1 else "bid_vol_1"
    l1_col = TARGET_ASK_VOL.start if side == 1 else TARGET_BID_VOL.start
    l1_vol = raw_step_new[:, l1_col]
    abs_sv = np.abs(np.sinh(raw_step_new[:, TARGET_FLOW.start + 2]))
    abs_ofi10 = np.abs(np.sinh(raw_step_new[:, TARGET_FLOW.start + 4]))

    sp_pct = train_ref.percentile_of("spread", spread)
    l1_pct = train_ref.percentile_of(l1_metric, l1_vol)
    sv_pct = train_ref.percentile_of("abs_signed_vol", abs_sv)
    ofi_pct = train_ref.percentile_of("abs_ofi_10", abs_ofi10)

    sp_p99 = train_ref.train_quantile("spread", 99.0)
    sp_max = train_ref.train_quantile("spread", 100.0)
    l1_p01 = train_ref.train_quantile(l1_metric, 1.0)
    l1_p99 = train_ref.train_quantile(l1_metric, 99.0)
    sv_p99 = train_ref.train_quantile("abs_signed_vol", 99.0)
    sv_max = train_ref.train_quantile("abs_signed_vol", 100.0)

    return {
        "n_starts": int(len(raw_step_new)),
        "n_capped": int(np.sum(capped)),
        "capped_share": float(np.mean(capped)),
        "spread_mean_ticks": float(np.mean(spread)),
        "spread_p95_ticks": float(np.percentile(spread, 95.0)),
        "spread_pct_mean": float(np.mean(sp_pct)),
        "spread_pct_median": float(np.median(sp_pct)),
        "spread_pct_p95": float(np.percentile(sp_pct, 95.0)),
        "spread_gt_p99_share": float(np.mean(spread > sp_p99)),
        "spread_gt_max_share": float(np.mean(spread > sp_max)),
        "l1_vol_mean": float(np.mean(l1_vol)),
        "l1_vol_pct_mean": float(np.mean(l1_pct)),
        "l1_vol_pct_median": float(np.median(l1_pct)),
        "l1_vol_pct_p05": float(np.percentile(l1_pct, 5.0)),
        "l1_vol_pct_p95": float(np.percentile(l1_pct, 95.0)),
        "l1_vol_lt_p01_share": float(np.mean(l1_vol < l1_p01)),
        "l1_vol_gt_p99_share": float(np.mean(l1_vol > l1_p99)),
        "abs_signed_vol_pct_mean": float(np.mean(sv_pct)),
        "abs_signed_vol_pct_median": float(np.median(sv_pct)),
        "abs_signed_vol_gt_p99_share": float(np.mean(abs_sv > sv_p99)),
        "abs_signed_vol_gt_max_share": float(np.mean(abs_sv > sv_max)),
        "abs_ofi_10_pct_mean": float(np.mean(ofi_pct)),
        "train_ref_thresholds": {
            "spread_p99": sp_p99,
            "spread_max": sp_max,
            "l1_vol_p01": l1_p01,
            "l1_vol_p99": l1_p99,
            "abs_signed_vol_p99": sv_p99,
            "abs_signed_vol_max": sv_max,
        },
    }


@dataclass(frozen=True)
class BatchInjectionResult:
    """Injected `RolloutStarts` copy plus per-start mechanical diagnostics and OOR summary."""

    starts: RolloutStarts
    raw_step_new: np.ndarray  # (M, 45) float64
    delta_mid: np.ndarray  # (M,) float64
    impact_0: np.ndarray  # (M,) float64
    exec_cost_ticks: np.ndarray  # (M,) float64
    q_filled: np.ndarray  # (M,) int64
    capped: np.ndarray  # (M,) bool
    levels_hit: np.ndarray  # (M,) int64
    levels_cleared: np.ndarray  # (M,) int64
    vol_taken_l1: np.ndarray  # (M,) int64
    opp_l1_vol_before: np.ndarray  # (M,) int64
    opp_depth_l5_before: np.ndarray  # (M,) int64
    oor_summary: dict[str, Any] | None = None


def inject_starts(
    starts: RolloutStarts,
    side: int,
    q: int | float,
    *,
    transform: GANTransform,
    fill_l10_vol: float | None = None,
    raw_steps: np.ndarray | None = None,
    day_arrays: list[DayArrays] | None = None,
    book_only: bool = False,
    train_ref: TrainBookReference | None = None,
) -> BatchInjectionResult:
    """Apply a market order `(side, q)` to every start book in `starts`, returning a modified copy.

    Prefers exact unclipped raw start steps via `raw_steps` or `day_arrays` (falling back to
    inversing and projecting `starts.init_hist_norm[:, -1]` when neither is supplied). Writes the
    injected book back into `init_hist_norm[:, -1]` and `init_mid` so `run_rollouts` runs unchanged.
    """
    m = len(starts.init_mid)
    if fill_l10_vol is None:
        if train_ref is None:
            raise ValueError("either fill_l10_vol or train_ref must be provided")
        fill_vol = train_ref.refill_vol(side)
    else:
        fill_vol = float(fill_l10_vol)

    if raw_steps is not None:
        base_raw = np.asarray(raw_steps, dtype=np.float64)
        if base_raw.shape != (m, TARGET_DIM):
            raise ValueError(f"expected raw_steps shape ({m}, {TARGET_DIM}), got {base_raw.shape}")
    elif day_arrays is not None:
        base_raw = extract_start_raw_steps(starts, day_arrays)
    else:
        approx_raw = transform.inverse_target(starts.init_hist_norm[:, -1])
        base_raw, _, _ = project_target(approx_raw, prev_mid=None)

    new_mid = np.empty(m, dtype=np.float64)
    delta_mid = np.empty(m, dtype=np.float64)
    impact_0 = np.empty(m, dtype=np.float64)
    exec_cost = np.empty(m, dtype=np.float64)
    raw_step_new = np.empty((m, TARGET_DIM), dtype=np.float64)
    q_filled = np.empty(m, dtype=np.int64)
    capped = np.empty(m, dtype=bool)
    levels_hit = np.empty(m, dtype=np.int64)
    levels_cleared = np.empty(m, dtype=np.int64)
    vol_taken_l1 = np.empty(m, dtype=np.int64)
    opp_l1_before = np.empty(m, dtype=np.int64)
    opp_depth_l5_before = np.empty(m, dtype=np.int64)

    for i in range(m):
        res = inject_order_single(
            float(starts.init_mid[i]),
            base_raw[i],
            side=side,
            q=q,
            fill_l10_vol=fill_vol,
            book_only=book_only,
        )
        new_mid[i] = res.new_mid
        delta_mid[i] = res.delta_mid
        impact_0[i] = res.impact_0
        exec_cost[i] = res.exec_cost_ticks
        raw_step_new[i] = res.raw_step_new
        q_filled[i] = res.q_filled
        capped[i] = res.capped
        levels_hit[i] = res.levels_hit
        levels_cleared[i] = res.levels_cleared
        vol_taken_l1[i] = res.vol_taken_l1
        opp_l1_before[i] = res.opp_l1_vol_before
        opp_depth_l5_before[i] = res.opp_depth_l5_before

    n_capped = int(np.sum(capped))
    if n_capped > 0:
        side_lbl = "buy" if side == 1 else "sell"
        logger.warning(
            "inject_starts(%s q=%s): %d / %d (%.2f%%) start books capped at 10 levels",
            side_lbl,
            q,
            n_capped,
            m,
            100.0 * n_capped / max(m, 1),
        )

    new_hist_norm = starts.init_hist_norm.copy()
    new_hist_norm[:, -1, :] = transform.transform_target(raw_step_new, dequantise=False, dtype=np.float32)

    new_starts = replace(
        starts,
        init_mid=new_mid,
        init_hist_norm=new_hist_norm,
    )

    oor = summarize_oor(raw_step_new, side, capped, train_ref) if train_ref is not None else None

    return BatchInjectionResult(
        starts=new_starts,
        raw_step_new=raw_step_new,
        delta_mid=delta_mid,
        impact_0=impact_0,
        exec_cost_ticks=exec_cost,
        q_filled=q_filled,
        capped=capped,
        levels_hit=levels_hit,
        levels_cleared=levels_cleared,
        vol_taken_l1=vol_taken_l1,
        opp_l1_vol_before=opp_l1_before,
        opp_depth_l5_before=opp_depth_l5_before,
        oor_summary=oor,
    )
