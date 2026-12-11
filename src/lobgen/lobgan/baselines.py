"""Baseline models for LOB GAN evaluation:
  1. PersistenceBaseline  — repeat-last-book (dm = 0, S_{t+1} = S_t, F_{t+1} = F_t)
  2. GaussianVAR1Baseline — ridge-regularised VAR(1) in normalised space with Gaussian residuals
  3. KNNAnalogBaseline    — k-nearest-neighbour (k=50) analog resampler over training states

Every baseline is fitted strictly on training days of the chosen split (zero look-ahead) and
exposes the same `sample_step(state_norm, flow_norm, hist_norm, ctx_norm, rng) -> raw (B, 45)`
interface used by `lobgen.lobgan.simulate.run_rollouts`.

CLI:
  uv run python -m lobgen.lobgan.baselines --split A --res 2s
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lobgen.common import config_sample6m as cfg
from lobgen.common.metrics import (
    compute_checkpoint_score,
    evaluate_64s_blocks,
    evaluate_one_step,
    evaluate_probabilistic_forecast,
    fit_train_quantile_bins,
)
from lobgen.common.transforms import (
    FLOW_DIM,
    GANTransform,
    STATE_DIM,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_STATE,
    TARGET_VOL,
    project_target,
)
from lobgen.lobgan.dataset import DayArrays, load_day_arrays
from lobgen.lobgan.simulate import RolloutStarts, run_rollouts, sample_rollout_starts


class PersistenceBaseline:
    """Repeat-last-book baseline: dm = 0, S_{t+1} = S_t, F_{t+1} = F_t."""

    def __init__(self, transform: GANTransform):
        self.transform = transform

    def sample_step(
        self,
        state_norm: np.ndarray,
        flow_norm: np.ndarray,
        hist_norm: np.ndarray,
        ctx_norm: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        del hist_norm, ctx_norm, rng
        b = len(state_norm)
        out = np.empty((b, TARGET_DIM), dtype=np.float64)
        out[:, TARGET_DM] = 0.0
        out[:, TARGET_STATE] = self.transform.inverse_state(state_norm)
        out[:, TARGET_FLOW] = self.transform.inverse_flow(flow_norm)
        return out


@dataclass
class GaussianVAR1Baseline:
    """Gaussian VAR(1) in normalised space: Y_{t+1} = [Y_t, ctx_t, 1] @ W + eps, eps ~ N(0, L L^T)."""

    transform: GANTransform
    coef: np.ndarray  # (P, 45) float64
    chol: np.ndarray  # (45, 45) float64 lower Cholesky factor of residual covariance
    n_train_pairs: int

    @classmethod
    def fit(
        cls,
        train_days: list[DayArrays],
        transform: GANTransform,
        *,
        ridge: float = 1e-3,
        cov_jitter: float = 1e-6,
    ) -> GaussianVAR1Baseline:
        """Fit VAR(1) strictly on training days using exact day-by-day sufficient statistics."""
        # Regressor X_t = [Y_t (45), ctx_t (8), 1 (1)] -> P = 54
        p_dim = TARGET_DIM + 8 + 1
        xtx = np.zeros((p_dim, p_dim), dtype=np.float64)
        xty = np.zeros((p_dim, TARGET_DIM), dtype=np.float64)
        yty = np.zeros((TARGET_DIM, TARGET_DIM), dtype=np.float64)
        n_pairs = 0

        for arr in train_days:
            n = len(arr) - 1
            if n <= 0:
                continue
            x = np.concatenate(
                [
                    arr.norm_step[:-1].astype(np.float64),
                    arr.norm_ctx[:-1].astype(np.float64),
                    np.ones((n, 1), dtype=np.float64),
                ],
                axis=1,
            )
            y = arr.norm_step[1:].astype(np.float64)
            xtx += x.T @ x
            xty += x.T @ y
            yty += y.T @ y
            n_pairs += n

        if n_pairs == 0:
            raise ValueError("no training pairs available for VAR(1)")

        # Ridge penalty on weights only (do not penalise intercept)
        reg = np.eye(p_dim, dtype=np.float64) * (ridge * n_pairs)
        reg[-1, -1] = 0.0
        coef = np.linalg.solve(xtx + reg, xty)

        # Residual covariance: (Y - XW)^T (Y - XW) / n_pairs
        sse = yty - coef.T @ xty - xty.T @ coef + coef.T @ xtx @ coef
        cov = 0.5 * (sse + sse.T) / n_pairs
        # Project eigenvalues to >= cov_jitter for guaranteed positive-definiteness
        eigvals, eigvecs = np.linalg.eigh(cov)
        cov_pd = (eigvecs * np.maximum(eigvals, cov_jitter)) @ eigvecs.T
        chol = np.linalg.cholesky(cov_pd)
        return cls(transform=transform, coef=coef, chol=chol, n_train_pairs=n_pairs)

    def sample_step(
        self,
        state_norm: np.ndarray,
        flow_norm: np.ndarray,
        hist_norm: np.ndarray,
        ctx_norm: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        del state_norm, flow_norm
        b = len(hist_norm)
        x = np.concatenate(
            [
                hist_norm[:, -1, :].astype(np.float64),
                ctx_norm.astype(np.float64),
                np.ones((b, 1), dtype=np.float64),
            ],
            axis=1,
        )
        mean_z = x @ self.coef
        eps = rng.standard_normal((b, TARGET_DIM)) @ self.chol.T
        return self.transform.inverse_target(mean_z + eps)


class KNNAnalogBaseline:
    """k-nearest-neighbour analog resampler over normalised training states [S_t, F_t, ctx_t].

    For each query condition, finds the `k` nearest training transitions (Euclidean distance in
    normalised feature space) and draws one neighbour uniformly at random, emitting its observed
    raw successor `Y_{j+1}`. Also supports computing conditional variance of `dv` across the `k`
    neighbours (reference for checking GAN conditional-variance collapse).
    """

    def __init__(
        self,
        bank_keys: np.ndarray,
        bank_next_raw: np.ndarray,
        *,
        k: int = 50,
        query_chunk: int = 2048,
    ):
        self.bank_keys = np.ascontiguousarray(bank_keys, dtype=np.float32)  # (N_bank, D)
        self.bank_norms_sq = np.sum(self.bank_keys * self.bank_keys, axis=1)  # (N_bank,)
        self.bank_next_raw = np.ascontiguousarray(bank_next_raw, dtype=np.float32)  # (N_bank, 45)
        self.k = min(k, len(self.bank_keys))
        self.query_chunk = query_chunk
        self._bank_t = torch.from_numpy(self.bank_keys)
        self._bank_norm_t = torch.from_numpy(self.bank_norms_sq)

    @classmethod
    def fit(
        cls,
        train_days: list[DayArrays],
        *,
        k: int = 50,
        max_bank_size: int = 50_000,
        seed: int = 0,
        query_chunk: int = 2048,
    ) -> KNNAnalogBaseline:
        """Build the training analog bank strictly from `train_days` (stratified uniform subsample if larger)."""
        counts = [max(len(arr) - 1, 0) for arr in train_days]
        total = sum(counts)
        if total == 0:
            raise ValueError("no training pairs available for k-NN bank")

        rng = np.random.default_rng(seed)
        if total <= max_bank_size:
            keys_list = []
            next_list = []
            for arr in train_days:
                if len(arr) <= 1:
                    continue
                k_arr = np.concatenate(
                    [arr.norm_step[:-1, TARGET_STATE], arr.norm_step[:-1, TARGET_FLOW], arr.norm_ctx[:-1]],
                    axis=1,
                )
                keys_list.append(k_arr)
                next_list.append(arr.raw_step[1:].astype(np.float32))
            return cls(np.concatenate(keys_list, axis=0), np.concatenate(next_list, axis=0), k=k, query_chunk=query_chunk)

        # Stratified allocation proportional to day length
        key_dim = STATE_DIM + FLOW_DIM + 8
        bank_keys = np.empty((max_bank_size, key_dim), dtype=np.float32)
        bank_next = np.empty((max_bank_size, TARGET_DIM), dtype=np.float32)
        offsets = np.cumsum([0, *counts])
        chosen = rng.choice(total, size=max_bank_size, replace=False)
        chosen.sort()

        write_pos = 0
        for di, arr in enumerate(train_days):
            lo, hi = int(offsets[di]), int(offsets[di + 1])
            s0 = int(np.searchsorted(chosen, lo, side="left"))
            s1 = int(np.searchsorted(chosen, hi, side="left"))
            if s0 == s1:
                continue
            local_t = chosen[s0:s1] - lo
            n_take = len(local_t)
            bank_keys[write_pos : write_pos + n_take, :STATE_DIM] = arr.norm_step[local_t, TARGET_STATE]
            bank_keys[write_pos : write_pos + n_take, STATE_DIM : STATE_DIM + FLOW_DIM] = arr.norm_step[
                local_t, TARGET_FLOW
            ]
            bank_keys[write_pos : write_pos + n_take, STATE_DIM + FLOW_DIM :] = arr.norm_ctx[local_t]
            bank_next[write_pos : write_pos + n_take] = arr.raw_step[local_t + 1].astype(np.float32)
            write_pos += n_take

        return cls(bank_keys[:write_pos], bank_next[:write_pos], k=k, query_chunk=query_chunk)

    def _query_keys(self, state_norm: np.ndarray, flow_norm: np.ndarray, ctx_norm: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(
            np.concatenate([state_norm, flow_norm, ctx_norm], axis=1),
            dtype=np.float32,
        )

    @torch.no_grad()
    def topk_indices(self, queries: np.ndarray) -> np.ndarray:
        """Return (Q, k) indices of the k nearest bank states using multi-threaded PyTorch topk."""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        n_q = len(q)
        out = np.empty((n_q, self.k), dtype=np.int64)
        bank_t_tr = self._bank_t.t()

        for i0 in range(0, n_q, self.query_chunk):
            i1 = min(i0 + self.query_chunk, n_q)
            qc = torch.from_numpy(q[i0:i1])
            q_norm_sq = (qc * qc).sum(dim=1, keepdim=True)
            dist2 = q_norm_sq + self._bank_norm_t.unsqueeze(0) - 2.0 * (qc @ bank_t_tr)
            if self.k < len(self.bank_keys):
                _, idx = torch.topk(dist2, k=self.k, dim=1, largest=False, sorted=False)
                out[i0:i1] = idx.numpy()
            else:
                out[i0:i1] = np.broadcast_to(np.arange(self.k, dtype=np.int64), (i1 - i0, self.k))
        return out

    def sample_step(
        self,
        state_norm: np.ndarray,
        flow_norm: np.ndarray,
        hist_norm: np.ndarray,
        ctx_norm: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        del hist_norm
        queries = self._query_keys(state_norm, flow_norm, ctx_norm)
        nn_idx = self.topk_indices(queries)
        pick = rng.integers(0, self.k, size=len(queries))
        chosen = nn_idx[np.arange(len(queries)), pick]
        return self.bank_next_raw[chosen].astype(np.float64)

    def conditional_dv_variance(
        self,
        state_norm: np.ndarray,
        flow_norm: np.ndarray,
        ctx_norm: np.ndarray,
    ) -> np.ndarray:
        """Mean conditional variance of next-step level-1..10 volumes across k neighbours (shape (20,)).

        Note: for fixed current state S_t, Var(v_{t+1} - v_t | S_t) == Var(v_{t+1} | S_t).
        """
        queries = self._query_keys(state_norm, flow_norm, ctx_norm)
        nn_idx = self.topk_indices(queries)
        # (Q, k, 20)
        neigh_vol = self.bank_next_raw[nn_idx][:, :, TARGET_VOL].astype(np.float64)
        return np.mean(np.var(neigh_vol, axis=1), axis=0)


def sample_fixed_pairs(
    day_arrays: list[DayArrays],
    *,
    n_pairs: int,
    history_steps: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Deterministically sample `n_pairs` valid one-step transitions from `day_arrays`."""
    counts = [max(len(arr) - history_steps, 0) for arr in day_arrays]
    total = sum(counts)
    if total == 0:
        raise ValueError("no valid pairs available")
    offsets = np.cumsum([0, *counts])

    rng = np.random.default_rng(seed)
    replace = n_pairs > total
    flat_idx = rng.choice(total, size=n_pairs, replace=replace)
    flat_idx.sort()

    m = len(flat_idx)
    prev_mid = np.empty(m, dtype=np.float64)
    prev_raw_state = np.empty((m, STATE_DIM), dtype=np.float64)
    real_next_raw = np.empty((m, TARGET_DIM), dtype=np.float64)
    state_norm = np.empty((m, STATE_DIM), dtype=np.float32)
    flow_norm = np.empty((m, FLOW_DIM), dtype=np.float32)
    hist_norm = np.empty((m, history_steps, TARGET_DIM), dtype=np.float32)
    ctx_norm = np.empty((m, 8), dtype=np.float32)

    for out_i, idx in enumerate(flat_idx):
        di = int(np.searchsorted(offsets, idx, side="right") - 1)
        t = int(idx - offsets[di]) + (history_steps - 1)
        arr = day_arrays[di]
        prev_mid[out_i] = arr.mid[t]
        prev_raw_state[out_i] = arr.raw_step[t, TARGET_STATE]
        real_next_raw[out_i] = arr.raw_step[t + 1]
        state_norm[out_i] = arr.norm_step[t, TARGET_STATE]
        flow_norm[out_i] = arr.norm_step[t, TARGET_FLOW]
        hist_norm[out_i] = arr.norm_step[t - history_steps + 1 : t + 1]
        ctx_norm[out_i] = arr.norm_ctx[t]

    return {
        "prev_mid": prev_mid,
        "prev_raw_state": prev_raw_state,
        "real_next_raw": real_next_raw,
        "state_norm": state_norm,
        "flow_norm": flow_norm,
        "hist_norm": hist_norm,
        "ctx_norm": ctx_norm,
    }


def evaluate_model_suite(
    name: str,
    step_fn,
    transform: GANTransform,
    *,
    res: str,
    val_pairs: dict[str, np.ndarray],
    val_starts: RolloutStarts,
    test_pairs: dict[str, np.ndarray],
    test_starts: RolloutStarts,
    forecast_starts: RolloutStarts,
    train_bins: dict[str, np.ndarray],
    n_test_paths: int = 8,
    n_forecast_paths: int = 64,
    seed: int = 0,
) -> dict:
    """Evaluate any one-step sampler on validation checkpoint score, test one-step/64 s realism, and forecasts."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Validation checkpoint score (20k fixed pairs + 500 x 1 64 s rollouts)
    val_raw_gen = step_fn(
        val_pairs["state_norm"],
        val_pairs["flow_norm"],
        val_pairs["hist_norm"],
        val_pairs["ctx_norm"],
        rng,
    )
    val_proj_gen, _, val_step_stats = project_target(val_raw_gen, prev_mid=val_pairs["prev_mid"])
    val_roll = run_rollouts(val_starts, step_fn, transform, res=res, n_paths=1, seed=seed + 1)
    val_ckpt = compute_checkpoint_score(
        val_pairs["prev_raw_state"],
        val_pairs["real_next_raw"],
        val_proj_gen,
        val_starts.real_future,
        val_roll.paths,
    )

    # 2. Test one-step realism
    test_raw_gen = step_fn(
        test_pairs["state_norm"],
        test_pairs["flow_norm"],
        test_pairs["hist_norm"],
        test_pairs["ctx_norm"],
        rng,
    )
    test_proj_gen, _, test_step_stats = project_target(test_raw_gen, prev_mid=test_pairs["prev_mid"])
    one_step_res = evaluate_one_step(
        test_pairs["prev_raw_state"],
        test_pairs["real_next_raw"],
        test_proj_gen,
        train_bins=train_bins,
    )

    # 3. Test 64 s block rollout realism
    test_roll = run_rollouts(test_starts, step_fn, transform, res=res, n_paths=n_test_paths, seed=seed + 2)
    block_res = evaluate_64s_blocks(
        test_starts.real_future,
        test_roll.paths,
        train_bins=train_bins,
    )

    # 4. Test probabilistic forecasting (CRPS & 80% coverage at 2, 10, 60 s)
    fc_roll = run_rollouts(
        forecast_starts,
        step_fn,
        transform,
        res=res,
        n_paths=n_forecast_paths,
        seed=seed + 3,
    )
    fc_res = evaluate_probabilistic_forecast(
        forecast_starts.real_future,
        fc_roll.paths,
        step_s=cfg.step_s(res),
        horizons_s=(2, 10, 60),
    )

    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "elapsed_s": round(elapsed, 2),
        "val_checkpoint": val_ckpt.to_dict(),
        "val_book_validity": {
            "one_step_projection_rate": val_step_stats.projection_rate,
            "one_step_invalid_rate": val_step_stats.invalid_book_rate,
            "rollout_projection_rate": val_roll.projection_stats.projection_rate,
            "rollout_invalid_rate": val_roll.projection_stats.invalid_book_rate,
        },
        "test_one_step": one_step_res,
        "test_64s_blocks": block_res,
        "test_book_validity": {
            "one_step_projection_rate": test_step_stats.projection_rate,
            "one_step_invalid_rate": test_step_stats.invalid_book_rate,
            "rollout_projection_rate": test_roll.projection_stats.projection_rate,
            "rollout_invalid_rate": test_roll.projection_stats.invalid_book_rate,
        },
        "test_forecast": fc_res,
    }


def run_baselines(
    *,
    split: str = "A",
    res: str = "2s",
    n_val_pairs: int = 20_000,
    n_val_starts: int = 500,
    n_test_pairs: int = 20_000,
    n_test_starts: int = 2_000,
    n_test_paths: int = 20,
    n_forecast_starts: int = 200,
    n_forecast_paths: int = 200,
    knn_bank_size: int = 50_000,
    knn_k: int = 50,
    seed: int = 42,
    out_path: Path | None = None,
) -> dict:
    """Fit and evaluate Persistence, Gaussian VAR(1), and k-NN analog resampler on `split` at `res`."""
    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    w = cfg.block_steps(res)

    print(f"[baselines] split={split} res={res} | train={len(sp['train'])} val={len(sp['val'])} test={len(sp['test'])} days")
    tf = GANTransform.fit_days(sp["train"], res=res, split=split)

    train_arrs = [load_day_arrays(d, res, tf) for d in sp["train"]]
    val_arrs = [load_day_arrays(d, res, tf) for d in sp["val"]]
    test_arrs = [load_day_arrays(d, res, tf) for d in sp["test"]]

    print("[baselines] fitting train-quantile bins for KL/JS...")
    train_bins = fit_train_quantile_bins([a.raw_step for a in train_arrs], block_steps=w)

    val_pairs = sample_fixed_pairs(val_arrs, n_pairs=n_val_pairs, history_steps=w, seed=seed)
    val_starts = sample_rollout_starts(val_arrs, n_starts=n_val_starts, horizon_steps=w, res=res, seed=seed + 10)
    test_pairs = sample_fixed_pairs(test_arrs, n_pairs=n_test_pairs, history_steps=w, seed=seed + 20)
    test_starts = sample_rollout_starts(test_arrs, n_starts=n_test_starts, horizon_steps=w, res=res, seed=seed + 30)
    forecast_starts = sample_rollout_starts(
        test_arrs, n_starts=n_forecast_starts, horizon_steps=w, res=res, seed=seed + 40
    )

    print("[baselines] fitting Gaussian VAR(1) and k-NN analog bank on train days...")
    persist = PersistenceBaseline(tf)
    var1 = GaussianVAR1Baseline.fit(train_arrs, tf)
    knn = KNNAnalogBaseline.fit(train_arrs, k=knn_k, max_bank_size=knn_bank_size, seed=seed)

    # Reference conditional dv variance on validation pairs (for GAN collapse check)
    knn_val_dv_var = knn.conditional_dv_variance(
        val_pairs["state_norm"][:2000],
        val_pairs["flow_norm"][:2000],
        val_pairs["ctx_norm"][:2000],
    )

    results: dict[str, dict] = {}
    for name, model in (("persistence", persist), ("var1", var1), ("knn", knn)):
        print(f"[baselines] evaluating {name}...")
        res_dict = evaluate_model_suite(
            name,
            model.sample_step,
            tf,
            res=res,
            val_pairs=val_pairs,
            val_starts=val_starts,
            test_pairs=test_pairs,
            test_starts=test_starts,
            forecast_starts=forecast_starts,
            train_bins=train_bins,
            n_test_paths=n_test_paths,
            n_forecast_paths=n_forecast_paths,
            seed=seed,
        )
        vc = res_dict["val_checkpoint"]
        rt = res_dict["test_64s_blocks"]["realism_table"]
        fc = res_dict["test_forecast"]
        print(
            f"  {name:11s} | val_score={vc['score']:.4f} (dm_ks={vc['one_step_ks']['dm']:.4f}, "
            f"sp_ks={vc['one_step_ks']['spread']:.4f}, p0_gap={vc['p_zero_gap']:.4f}, "
            f"64s_ret_ks={vc['ks_64s_return']:.4f}) | "
            f"test price_ks={rt['price_realism']['ks']:.4f} vol_ks={rt['volume_realism']['ks']:.4f} | "
            f"crps_60s={fc['60s']['crps']:.3f} cov80_60s={fc['60s']['coverage_80']:.3f} "
            f"({res_dict['elapsed_s']}s)"
        )
        results[name] = res_dict

    payload = {
        "split": split,
        "res": res,
        "seed": seed,
        "config": {
            "n_val_pairs": n_val_pairs,
            "n_val_starts": n_val_starts,
            "n_test_pairs": n_test_pairs,
            "n_test_starts": n_test_starts,
            "n_test_paths": n_test_paths,
            "n_forecast_starts": n_forecast_starts,
            "n_forecast_paths": n_forecast_paths,
            "knn_bank_size": knn_bank_size,
            "knn_k": knn_k,
        },
        "knn_val_cond_dv_var_l1": {
            "ask_1": float(knn_val_dv_var[0]),
            "bid_1": float(knn_val_dv_var[10]),
            "mean_20": float(knn_val_dv_var.mean()),
        },
        "models": results,
    }

    target_path = (
        cfg.OUT_DIR / "lobgan" / "baselines" / f"split_{split}_{res}.json"
        if out_path is None
        else Path(out_path)
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[baselines] saved -> {target_path}")
    return payload


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit and evaluate LOB GAN baselines (persistence, VAR(1), k-NN).")
    p.add_argument("--split", default="A", help="Split name: A, B0..B3, or C (default: A)")
    p.add_argument("--res", default="2s", choices=tuple(cfg.RESOLUTIONS), help="Resolution (default: 2s)")
    p.add_argument("--n-val-pairs", type=int, default=20_000)
    p.add_argument("--n-val-starts", type=int, default=500)
    p.add_argument("--n-test-pairs", type=int, default=20_000)
    p.add_argument("--n-test-starts", type=int, default=2_000)
    p.add_argument("--n-test-paths", type=int, default=20)
    p.add_argument("--n-forecast-starts", type=int, default=200)
    p.add_argument("--n-forecast-paths", type=int, default=200)
    p.add_argument("--knn-bank-size", type=int, default=50_000)
    p.add_argument("--knn-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_baselines(
        split=args.split,
        res=args.res,
        n_val_pairs=args.n_val_pairs,
        n_val_starts=args.n_val_starts,
        n_test_pairs=args.n_test_pairs,
        n_test_starts=args.n_test_starts,
        n_test_paths=args.n_test_paths,
        n_forecast_starts=args.n_forecast_starts,
        n_forecast_paths=args.n_forecast_paths,
        knn_bank_size=args.knn_bank_size,
        knn_k=args.knn_k,
        seed=args.seed,
        out_path=args.out,
    )
