"""Per-day arrays and one-step transition pair dataset for the LOB GAN.

Each pair at (day, t) provides:
  - state:   S_t (39,), normalised, NOT dequantised
  - flow:    F_t (5,), normalised, NOT dequantised
  - history: [dm, S, F] over the last 64 s (W = 128/64/32 steps, ending at t), normalised, NOT dequantised
  - context: past-only slow context at t (8,), normalised, NOT dequantised
  - target:  Y_{t+1} = [dm_{t+1}, S_{t+1}, F_{t+1}] (45,), normalised, dequantised during training

Pairs are strictly within one day inside 07:30-15:00 UTC so the full 64 s history and target lie inside
the sample window (07:31:04-15:00 UTC target times -> 53,872 / 26,936 / 13,468 pairs per day at
0.5 s / 1 s / 2 s).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import sample_window_ns
from lobgen.common.context import RV_WINDOWS_S, build_day_context
from lobgen.common.transforms import (
    GANTransform,
    TARGET_FLOW,
    TARGET_STATE,
    extract_step_vectors,
)


@dataclass(frozen=True)
class DayArrays:
    """Sample-window arrays for one day, aligned to the snapshot grid in (07:30, 15:00] UTC."""

    day: date
    t_ns: np.ndarray  # (N,) int64
    mid: np.ndarray  # (N,) float64
    raw_step: np.ndarray  # (N, 45) float64 [dm, S, F] in raw units
    norm_step: np.ndarray  # (N, 45) float32 normalised, never dequantised
    norm_ctx: np.ndarray  # (N, 8) float32 normalised, never dequantised
    raw_ctx: np.ndarray | None = None  # (N, 8) float64 raw slow context
    pre_dm: np.ndarray | None = None  # (K_600,) float64 trailing dm immediately before sample window

    def __len__(self) -> int:
        return len(self.t_ns)

    def trailing_dm(self, t: int, window_steps: int) -> np.ndarray:
        """Return the `window_steps` realised dm values ending at index `t` (inclusive), using pre-window history."""
        start = t - window_steps + 1
        if start >= 0:
            return self.raw_step[start : t + 1, 0].copy()
        need_pre = -start
        tail = self.raw_step[: t + 1, 0]
        if self.pre_dm is None or len(self.pre_dm) == 0:
            pad = np.zeros(need_pre, dtype=np.float64)
        elif len(self.pre_dm) >= need_pre:
            pad = self.pre_dm[-need_pre:]
        else:
            pad = np.concatenate([np.zeros(need_pre - len(self.pre_dm), dtype=np.float64), self.pre_dm])
        return np.concatenate([pad, tail])


def load_day_arrays(day: date, res: str, transform: GANTransform) -> DayArrays:
    """Load one day's snapshots, compute causal context on the full recording window, and slice to 07:30-15:00 UTC."""
    fesx = pd.read_parquet(cfg.snapshot_path("fesx", res, day))
    vx = pd.read_parquet(cfg.snapshot_path("vstoxx_ctx", res, day))

    mid, dm, state, flow = extract_step_vectors(fesx)
    ctx = build_day_context(fesx, vx, day, res)

    t_ns = fesx["t_ns"].to_numpy(dtype=np.int64)
    s0, s1 = sample_window_ns(day)
    in_s = (t_ns > s0) & (t_ns <= s1)
    first_in = int(np.flatnonzero(in_s)[0])
    k_600 = int(round(max(RV_WINDOWS_S) / cfg.step_s(res)))
    pre_start = max(0, first_in - k_600)
    pre_dm = dm[pre_start:first_in].astype(np.float64, copy=True)

    raw_step = np.concatenate([dm[in_s, None], state[in_s], flow[in_s]], axis=1)
    raw_ctx = ctx[in_s].astype(np.float64, copy=True)
    norm_step = transform.transform_target(raw_step, dequantise=False, dtype=np.float32)
    norm_ctx = transform.transform_context(raw_ctx, dtype=np.float32)

    return DayArrays(
        day=day,
        t_ns=t_ns[in_s],
        mid=mid[in_s],
        raw_step=raw_step,
        norm_step=norm_step,
        norm_ctx=norm_ctx,
        raw_ctx=raw_ctx,
        pre_dm=pre_dm,
    )


class GANPairDataset(Dataset):
    """One-step transition pairs (condition at t -> target at t+1) over a date-ordered list of days."""

    def __init__(
        self,
        days: list[date],
        res: str,
        transform: GANTransform,
        *,
        dequantise: bool = True,
        history_steps: int | None = None,
        seed: int | None = None,
    ):
        if not days:
            raise ValueError("days list is empty")
        if days != sorted(days) or len(set(days)) != len(days):
            raise ValueError("days must be unique and in ascending date order")

        self.res = res
        self.transform = transform
        self.dequantise = dequantise
        self.history_steps = cfg.block_steps(res) if history_steps is None else history_steps
        self._seed = seed
        self._rng: np.random.Generator | None = None

        self.day_arrays: list[DayArrays] = [load_day_arrays(d, res, transform) for d in days]

        # Valid condition indices t satisfy: history [t - W + 1 .. t] and target t + 1 all within [0, N - 1].
        w = self.history_steps
        counts = []
        for arr in self.day_arrays:
            n_pairs = len(arr) - w
            if n_pairs <= 0:
                raise ValueError(f"{arr.day} {res}: only {len(arr)} steps, need > {w}")
            counts.append(n_pairs)
        self._offsets = np.cumsum([0, *counts])

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            if self._seed is None:
                self._rng = np.random.default_rng()
            else:
                worker_offset = 0 if info is None else info.id + 1
                self._rng = np.random.default_rng(self._seed + worker_offset)
        return self._rng

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def _locate(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        day_i = int(np.searchsorted(self._offsets, idx, side="right") - 1)
        t = int(idx - self._offsets[day_i]) + (self.history_steps - 1)
        return day_i, t

    def get_raw_pair(self, idx: int) -> tuple[float, np.ndarray]:
        """Return (prev_mid, raw_target_next) in raw units for diagnostics and baselines."""
        day_i, t = self._locate(idx)
        arr = self.day_arrays[day_i]
        return float(arr.mid[t]), arr.raw_step[t + 1].copy()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        day_i, t = self._locate(idx)
        arr = self.day_arrays[day_i]
        w = self.history_steps

        hist = arr.norm_step[t - w + 1 : t + 1]
        state = arr.norm_step[t, TARGET_STATE]
        flow = arr.norm_step[t, TARGET_FLOW]
        ctx = arr.norm_ctx[t]

        if self.dequantise:
            target = self.transform.transform_target(
                arr.raw_step[t + 1],
                dequantise=True,
                rng=self._get_rng(),
                dtype=np.float32,
            )
        else:
            target = arr.norm_step[t + 1]

        return {
            "state": torch.from_numpy(state.copy()),
            "flow": torch.from_numpy(flow.copy()),
            "history": torch.from_numpy(hist.copy()),
            "context": torch.from_numpy(ctx.copy()),
            "target": torch.from_numpy(target.copy()),
        }
