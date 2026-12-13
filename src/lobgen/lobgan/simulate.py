"""Vectorised autoregressive rollout simulator for LOB GAN and baselines.

Rollout rules:
  - Every step input is either generated (S, F, dm, and rv_300 / rv_600 recomputed from generated mids)
    or exogenous (time of day advanced per step, dst, VSTOXX held from start or scenario-fed).
  - After every generated step, `project_target(..., prev_mid=cur_mid)` enforces a valid discrete book
    and logs projection / invalid-book rates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS
from lobgen.common.context import RV_WINDOWS_S, time_of_day_features
from lobgen.common.transforms import (
    GANTransform,
    ProjectionStats,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_STATE,
    count_projection_adjustments,
    project_target,
)
from lobgen.lobgan.dataset import DayArrays


@dataclass(frozen=True)
class RolloutStarts:
    """Fixed collection of real start states and their realised future blocks for rollout evaluation."""

    day_indices: np.ndarray  # (M,) int64 index into `day_arrays`
    start_t: np.ndarray  # (M,) int64 condition index t inside day_arrays[day_i]
    init_mid: np.ndarray  # (M,) float64 mid[t]
    init_t_ns: np.ndarray  # (M,) int64 t_ns[t]
    init_hist_norm: np.ndarray  # (M, W, 45) float32
    init_raw_ctx: np.ndarray  # (M, 8) float64
    init_trailing_dm: np.ndarray  # (M, K_600) float64
    real_future: np.ndarray  # (M, H, 45) float64 realised steps [t+1 .. t+H]
    exog_raw_ctx: np.ndarray | None  # (M, H, 8) float64 real exogenous ctx at [t+1 .. t+H] if available


@dataclass(frozen=True)
class RolloutResult:
    """Generated rollout paths and book-validity diagnostics."""

    paths: np.ndarray  # (M, K, H, 45) float64 raw projected steps
    mids: np.ndarray  # (M, K, H) float64 mid prices after each step
    projection_stats: ProjectionStats
    raw_ctx_trace: np.ndarray | None = None  # (M, K, H, 8) float64 post-step raw context when requested
    per_col_adjusted: np.ndarray | None = None  # (45,) int64 per-column adjustment counts when requested


def sample_rollout_starts(
    day_arrays: list[DayArrays],
    *,
    n_starts: int,
    horizon_steps: int,
    res: str,
    history_steps: int | None = None,
    seed: int = 0,
    include_exog_future_ctx: bool = False,
) -> RolloutStarts:
    """Deterministically sample `n_starts` valid start indices across `day_arrays` (without replacement if possible).

    A start index `t` in day `d` is valid iff:
      - full 64 s history [t - W + 1 .. t] lies inside the day's sample window (`t >= W - 1`), and
      - full future horizon [t + 1 .. t + H] lies inside the same day (`t + H < len(day)`).
    """
    w = cfg.block_steps(res) if history_steps is None else history_steps
    k_600 = int(round(max(RV_WINDOWS_S) / cfg.step_s(res)))

    valid_pairs: list[tuple[int, int]] = []
    for di, arr in enumerate(day_arrays):
        max_t = len(arr) - horizon_steps - 1
        if max_t < w - 1:
            continue
        for t in range(w - 1, max_t + 1):
            valid_pairs.append((di, t))

    if not valid_pairs:
        raise ValueError(f"no valid rollout start positions for history={w}, horizon={horizon_steps}")

    rng = np.random.default_rng(seed)
    replace = n_starts > len(valid_pairs)
    chosen_idx = rng.choice(len(valid_pairs), size=n_starts, replace=replace)
    chosen_idx.sort()

    m = len(chosen_idx)
    day_indices = np.empty(m, dtype=np.int64)
    start_t = np.empty(m, dtype=np.int64)
    init_mid = np.empty(m, dtype=np.float64)
    init_t_ns = np.empty(m, dtype=np.int64)
    init_hist_norm = np.empty((m, w, 45), dtype=np.float32)
    init_raw_ctx = np.empty((m, 8), dtype=np.float64)
    init_trailing_dm = np.empty((m, k_600), dtype=np.float64)
    real_future = np.empty((m, horizon_steps, 45), dtype=np.float64)
    exog_raw_ctx = np.empty((m, horizon_steps, 8), dtype=np.float64) if include_exog_future_ctx else None

    for out_i, pair_i in enumerate(chosen_idx):
        di, t = valid_pairs[int(pair_i)]
        arr = day_arrays[di]
        day_indices[out_i] = di
        start_t[out_i] = t
        init_mid[out_i] = arr.mid[t]
        init_t_ns[out_i] = arr.t_ns[t]
        init_hist_norm[out_i] = arr.norm_step[t - w + 1 : t + 1]
        if arr.raw_ctx is not None:
            init_raw_ctx[out_i] = arr.raw_ctx[t]
        else:
            raise ValueError("DayArrays.raw_ctx is required for rollouts; load via load_day_arrays")
        init_trailing_dm[out_i] = arr.trailing_dm(t, k_600)
        real_future[out_i] = arr.raw_step[t + 1 : t + 1 + horizon_steps]
        if exog_raw_ctx is not None:
            exog_raw_ctx[out_i] = arr.raw_ctx[t + 1 : t + 1 + horizon_steps]

    return RolloutStarts(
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


# Step sampler signature:
#   step_fn(state_norm, flow_norm, hist_norm, ctx_norm, rng) -> raw_next_target (B, 45) float64
StepSamplerFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.random.Generator],
    np.ndarray,
]


def run_rollouts(
    starts: RolloutStarts,
    step_fn: StepSamplerFn,
    transform: GANTransform,
    *,
    res: str,
    horizon_steps: int | None = None,
    n_paths: int = 1,
    seed: int = 0,
    batch_size: int = 2048,
    hold_vstoxx: bool = True,
    return_ctx_trace: bool = False,
    track_per_col_projection: bool = False,
    freeze_rv: bool = False,
) -> RolloutResult:
    """Autoregressively roll out `n_paths` trajectories per start state for `horizon_steps` steps.

    Args:
        starts:                   RolloutStarts from `sample_rollout_starts`.
        step_fn:                  callable taking (state_norm, flow_norm, hist_norm, ctx_norm, rng) -> unprojected raw (B, 45).
        transform:                train-fitted GANTransform for re-normalising generated states and recomputed context.
        res:                      resolution string ('2s', '1s', '0p5s').
        horizon_steps:            number of steps to roll out (defaults to starts.real_future.shape[1]).
        n_paths:                  independent trajectories per start state.
        seed:                     RNG seed passed to `step_fn`.
        batch_size:               maximum parallel trajectories evaluated per `step_fn` call.
        hold_vstoxx:              if True (default), hold VSTOXX (vx_level, vx_chg_300, vx_valid) fixed at start values;
                                  if False, read exogenous VSTOXX from `starts.exog_raw_ctx`.
        return_ctx_trace:         if True, record the post-step raw context (M, K, H, 8) at every rollout step.
        track_per_col_projection: if True, count out-of-domain clamps and parity adjustments per target column (45,).
        freeze_rv:                if True, keep `rv_300` and `rv_600` fixed at their start values instead of feeding back
                                  generated mid changes (diagnostic for isolating volatility feedback loops).
    """
    m_starts = len(starts.init_mid)
    h_steps = starts.real_future.shape[1] if horizon_steps is None else horizon_steps
    w = starts.init_hist_norm.shape[1]
    dt = cfg.step_s(res)
    step_ns = int(round(dt * NS))
    k_300 = int(round(RV_WINDOWS_S[0] / dt))
    k_600 = int(round(RV_WINDOWS_S[1] / dt))

    if not hold_vstoxx and (starts.exog_raw_ctx is None or starts.exog_raw_ctx.shape[1] < h_steps):
        raise ValueError("hold_vstoxx=False requires starts.exog_raw_ctx covering horizon_steps")

    total = m_starts * n_paths
    paths_flat = np.empty((total, h_steps, 45), dtype=np.float64)
    mids_flat = np.empty((total, h_steps), dtype=np.float64)
    ctx_trace_flat = np.empty((total, h_steps, 8), dtype=np.float64) if return_ctx_trace else None
    per_col_adj = np.zeros(TARGET_DIM, dtype=np.int64) if track_per_col_projection else None

    # Expand start states across `n_paths`: trajectory index = start_i * n_paths + path_j
    rep_idx = np.repeat(np.arange(m_starts), n_paths)
    rng = np.random.default_rng(seed)

    total_steps = 0
    total_adjusted = 0
    total_values = 0
    total_invalid = 0
    total_parity = 0

    for b0 in range(0, total, batch_size):
        b1 = min(b0 + batch_size, total)
        idx = rep_idx[b0:b1]
        bs = b1 - b0

        cur_mid = starts.init_mid[idx].copy()
        cur_t_ns = starts.init_t_ns[idx].copy()
        hist_norm = starts.init_hist_norm[idx].copy()  # (bs, W, 45) float32
        raw_ctx = starts.init_raw_ctx[idx].copy()  # (bs, 8) float64
        dm_sq_buf = (starts.init_trailing_dm[idx] ** 2).copy()  # (bs, K_600) float64
        buf_pos = 0  # ring-buffer write pointer; oldest entry is at buf_pos

        # Maintain exact trailing sums of dm^2 over last k_300 and k_600 steps
        sum_600 = dm_sq_buf.sum(axis=1)
        sum_300 = dm_sq_buf[:, -k_300:].sum(axis=1)

        for step_i in range(h_steps):
            state_norm = hist_norm[:, -1, TARGET_STATE]
            flow_norm = hist_norm[:, -1, TARGET_FLOW]
            ctx_norm = transform.transform_context(raw_ctx, dtype=np.float32)

            raw_next = step_fn(state_norm, flow_norm, hist_norm, ctx_norm, rng)
            if per_col_adj is not None:
                per_col_adj += count_projection_adjustments(raw_next, prev_mid=cur_mid)
            proj_next, _, st = project_target(raw_next, prev_mid=cur_mid)

            total_steps += st.n_steps
            total_adjusted += st.n_values_adjusted
            total_values += st.n_values_total
            total_invalid += st.n_invalid_books
            total_parity += st.n_parity_adjusted

            dm_new = proj_next[:, TARGET_DM]
            cur_mid = cur_mid + dm_new
            paths_flat[b0:b1, step_i] = proj_next
            mids_flat[b0:b1, step_i] = cur_mid

            is_last = step_i + 1 == h_steps
            if is_last and ctx_trace_flat is None:
                break

            # Update ring buffer for rv_300 and rv_600 strictly from generated dm
            dm_sq_new = dm_new * dm_new
            old_600 = dm_sq_buf[:, buf_pos]
            pos_300 = (buf_pos + (k_600 - k_300)) % k_600
            old_300 = dm_sq_buf[:, pos_300]

            sum_600 = np.maximum(sum_600 - old_600 + dm_sq_new, 0.0)
            sum_300 = np.maximum(sum_300 - old_300 + dm_sq_new, 0.0)
            dm_sq_buf[:, buf_pos] = dm_sq_new
            buf_pos = (buf_pos + 1) % k_600

            # Advance time of day; update rv_300, rv_600 (unless frozen); hold or read exogenous VSTOXX
            cur_t_ns = cur_t_ns + step_ns
            sin_tod, cos_tod = time_of_day_features(cur_t_ns)
            if not freeze_rv:
                raw_ctx[:, 0] = np.sqrt(sum_300)
                raw_ctx[:, 1] = np.sqrt(sum_600)
            raw_ctx[:, 2] = sin_tod
            raw_ctx[:, 3] = cos_tod
            if not hold_vstoxx and starts.exog_raw_ctx is not None:
                raw_ctx[:, 4:8] = starts.exog_raw_ctx[idx, step_i, 4:8]

            if ctx_trace_flat is not None:
                ctx_trace_flat[b0:b1, step_i] = raw_ctx
            if is_last:
                break

            # Shift 64 s history window and append normalised projected step
            next_norm = transform.transform_target(proj_next, dequantise=False, dtype=np.float32)
            hist_norm[:, :-1, :] = hist_norm[:, 1:, :]
            hist_norm[:, -1, :] = next_norm

    stats = ProjectionStats(
        n_steps=total_steps,
        n_values_adjusted=total_adjusted,
        n_values_total=total_values,
        n_invalid_books=total_invalid,
        n_parity_adjusted=total_parity,
    )
    return RolloutResult(
        paths=paths_flat.reshape(m_starts, n_paths, h_steps, 45),
        mids=mids_flat.reshape(m_starts, n_paths, h_steps),
        projection_stats=stats,
        raw_ctx_trace=ctx_trace_flat.reshape(m_starts, n_paths, h_steps, 8) if ctx_trace_flat is not None else None,
        per_col_adjusted=per_col_adj,
    )
