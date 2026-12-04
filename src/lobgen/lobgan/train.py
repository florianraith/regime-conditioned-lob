"""WGAN-GP training loop for LOB GAN with EMA, fp32 gradient penalty and validation selection.

Training setup:
  - Objective:   WGAN-GP, lambda = 10, 5 critic steps per generator step
  - Optimiser:   Adam, lr = 1e-4, betas = (0.0, 0.9)
  - Batch:       1,024 pairs (vectorised day-boundary-safe sampler with on-the-fly target dequantisation)
  - Steps:       200,000 generator steps
  - EMA:         0.999 over generator (+ shared history GRU) — used for validation & simulation
  - Precision:   fp32 for gradient penalty
  - Selection:   every 2,000 generator steps on 20,000 fixed validation pairs + 500 x 1 64 s rollouts;
                 keep lowest-score EMA checkpoint.

CLI:
  uv run python -m lobgen.lobgan.train --config configs/sample6m_2s.yaml
  uv run python -m lobgen.lobgan.train --config configs/sample6m_2s.yaml --max-steps 50 --eval-every 25
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from lobgen.common import config_sample6m as cfg
from lobgen.common.metrics import compute_checkpoint_score
from lobgen.common.transforms import (
    GANTransform,
    STATE_PRICE_GAPS,
    STATE_VOL,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_STATE,
    dequantise_flow,
    project_target,
)
from lobgen.lobgan.baselines import sample_fixed_pairs
from lobgen.lobgan.dataset import DayArrays, load_day_arrays
from lobgen.lobgan.model import (
    GeneratorEMA,
    LOBGAN,
    ModelConfig,
    compute_gradient_penalty,
    make_gan_step_sampler,
)
from lobgen.lobgan.simulate import RolloutStarts, run_rollouts, sample_rollout_starts


@dataclass
class TrainConfig:
    """Full training configuration (serialised to YAML in every run directory)."""

    split: str = "A"
    res: str = "2s"
    seed: int = 42
    config_name: str | None = None
    run_id: str | None = None
    device: str = "auto"

    # WGAN-GP hyperparameters
    max_steps: int = 200_000
    batch_size: int = 1024
    n_critic: int = 5
    lambda_gp: float = 10.0
    lr: float = 1e-4
    betas: tuple[float, float] = (0.0, 0.9)
    ema_decay: float = 0.999
    dequantise: bool = True
    # Optional Gaussian noise on normalised training condition inputs (state, flow, history)
    # to teach the generator to mean-revert off-manifold states during closed-loop rollouts.
    cond_noise_std: float = 0.0
    # Flow fix: dequantise integer flows (n_upd, n_trd, signed_vol, OFI) in targets, discretise generated flows.
    discrete_flow: bool = False

    # Validation & checkpointing
    eval_every: int = 2_000
    log_every: int = 200
    n_val_pairs: int = 20_000
    n_val_rollouts: int = 500
    val_seed: int = 1234
    val_cond_dv_samples: int = 16
    val_cond_dv_contexts: int = 500

    # Architecture
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_yaml(cls, path: Path | str) -> TrainConfig:
        p = Path(path)
        raw = yaml.safe_load(p.read_text()) or {}
        model_raw = raw.pop("model", {}) or {}
        if "betas" in raw:
            raw["betas"] = tuple(float(x) for x in raw["betas"])
        valid = {f for f in cls.__dataclass_fields__ if f != "model"}
        kwargs = {k: v for k, v in raw.items() if k in valid}
        kwargs.setdefault("config_name", p.stem)
        return cls(**kwargs, model=ModelConfig.from_dict(model_raw))


def select_device(requested: str = "auto") -> torch.device:
    """Pick execution device: auto prefers CUDA -> MPS -> CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VectorisedPairBank:
    """Contiguous day-boundary-safe training pair bank for high-throughput WGAN-GP sampling.

    Stores all training days in flat float32 arrays (~420 MB for Split A at 2 s) and samples
    batches of 1,024 pairs with on-the-fly target dequantisation in <0.5 ms per batch, without
    ever crossing day boundaries. Conditions are never dequantised.
    """

    def __init__(
        self,
        day_arrays: list[DayArrays],
        transform: GANTransform,
        *,
        history_steps: int,
        dequantise: bool = True,
        seed: int = 0,
    ):
        self.history_steps = history_steps
        self.dequantise = dequantise
        self.transform = transform
        self.rng = np.random.default_rng(seed)

        # Concatenate days into contiguous arrays and record strictly valid condition indices `t`
        # (where [t - W + 1 .. t] and t + 1 all lie within the same day).
        norm_steps = []
        raw_steps = []
        norm_ctxs = []
        valid_t_chunks = []
        offset = 0
        for arr in day_arrays:
            n = len(arr)
            if n <= history_steps:
                raise ValueError(f"{arr.day}: only {n} steps, need > {history_steps}")
            norm_steps.append(arr.norm_step.astype(np.float32, copy=False))
            raw_steps.append(arr.raw_step.astype(np.float32, copy=False))
            norm_ctxs.append(arr.norm_ctx.astype(np.float32, copy=False))
            valid_t_chunks.append(np.arange(offset + history_steps - 1, offset + n - 1, dtype=np.int64))
            offset += n

        self.norm_step = np.ascontiguousarray(np.concatenate(norm_steps, axis=0), dtype=np.float32)
        self.raw_step = np.ascontiguousarray(np.concatenate(raw_steps, axis=0), dtype=np.float32)
        self.norm_ctx = np.ascontiguousarray(np.concatenate(norm_ctxs, axis=0), dtype=np.float32)
        self.valid_t = np.ascontiguousarray(np.concatenate(valid_t_chunks, axis=0), dtype=np.int64)
        self._hist_offsets = np.arange(-history_steps + 1, 1, dtype=np.int64)

        # Pre-cast transform constants to float32 for fast vectorised target dequantisation
        self._dm_mean = np.float32(transform.dm_mean)
        self._dm_std = np.float32(transform.dm_std)
        self._gap_mean = transform.gap_mean.astype(np.float32)
        self._gap_std = transform.gap_std.astype(np.float32)
        self._vol_cap = transform.vol_cap.astype(np.float32)
        self._vol_mean = transform.vol_mean.astype(np.float32)
        self._vol_std = transform.vol_std.astype(np.float32)
        self._flow_mean = transform.flow_mean.astype(np.float32)
        self._flow_std = transform.flow_std.astype(np.float32)

    def __len__(self) -> int:
        return len(self.valid_t)

    def _transform_dequantised_batch(self, raw_y: np.ndarray) -> np.ndarray:
        """Exact vectorised float32 equivalent of `GANTransform.transform_target(..., dequantise=True)`."""
        b = len(raw_y)
        out = np.empty((b, TARGET_DIM), dtype=np.float32)

        dm = raw_y[:, TARGET_DM] + self.rng.uniform(-0.25, 0.25, size=b).astype(np.float32)
        out[:, TARGET_DM] = (dm - self._dm_mean) / self._dm_std

        gaps = raw_y[:, 1:20] + self.rng.uniform(-0.5, 0.5, size=(b, 19)).astype(np.float32)
        out[:, 1:20] = (gaps - self._gap_mean) / self._gap_std

        vol = np.minimum(np.maximum(raw_y[:, 20:40], 0.0), self._vol_cap)
        vol = vol + self.rng.uniform(0.0, 1.0, size=(b, 20)).astype(np.float32)
        out[:, 20:40] = (np.sqrt(vol) - self._vol_mean) / self._vol_std

        flow = raw_y[:, TARGET_FLOW]
        if self.transform.discrete_flow:
            flow = dequantise_flow(flow, self.rng).astype(np.float32)
        out[:, TARGET_FLOW] = (flow - self._flow_mean) / self._flow_std
        return out

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        *,
        include_history: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        """Draw a random batch of valid training pairs on `device`."""
        choice = self.rng.integers(0, len(self.valid_t), size=batch_size)
        t = self.valid_t[choice]

        state = self.norm_step[t, TARGET_STATE]
        flow = self.norm_step[t, TARGET_FLOW]
        ctx = self.norm_ctx[t]

        if include_history:
            hist_idx = t[:, None] + self._hist_offsets[None, :]
            hist = self.norm_step[hist_idx]
        else:
            hist = None

        if self.dequantise:
            target = self._transform_dequantised_batch(self.raw_step[t + 1])
        else:
            target = self.norm_step[t + 1]

        return {
            "state": torch.from_numpy(state).to(device, non_blocking=True),
            "flow": torch.from_numpy(flow).to(device, non_blocking=True),
            "history": torch.from_numpy(hist).to(device, non_blocking=True) if hist is not None else None,
            "context": torch.from_numpy(ctx).to(device, non_blocking=True),
            "target": torch.from_numpy(target).to(device, non_blocking=True),
        }


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_validation(
    ema: GeneratorEMA,
    transform: GANTransform,
    *,
    res: str,
    device: torch.device,
    val_pairs: dict[str, np.ndarray],
    val_starts: RolloutStarts,
    seed: int,
    n_cond_dv_contexts: int = 500,
    n_cond_dv_samples: int = 16,
) -> dict:
    """Run validation evaluation using EMA weights: 20k pairs + 500 64 s rollouts + collapse diagnostics."""
    step_fn = make_gan_step_sampler(ema, transform, device)
    rng = np.random.default_rng(seed)

    # 1. One-step generation on fixed validation pairs
    gen_raw = step_fn(
        val_pairs["state_norm"],
        val_pairs["flow_norm"],
        val_pairs["hist_norm"],
        val_pairs["ctx_norm"],
        rng,
    )
    gen_proj, _, step_stats = project_target(gen_raw, prev_mid=val_pairs["prev_mid"])

    # 2. 500 validation rollouts of one 64 s block
    roll = run_rollouts(val_starts, step_fn, transform, res=res, n_paths=1, seed=seed + 1)

    ckpt = compute_checkpoint_score(
        val_pairs["prev_raw_state"],
        val_pairs["real_next_raw"],
        gen_proj,
        val_starts.real_future,
        roll.paths,
    )

    # 3. Conditional variance of generated dv (for comparison vs k-NN collapse baseline)
    n_c = min(n_cond_dv_contexts, len(val_pairs["state_norm"]))
    s_rep = np.repeat(val_pairs["state_norm"][:n_c], n_cond_dv_samples, axis=0)
    f_rep = np.repeat(val_pairs["flow_norm"][:n_c], n_cond_dv_samples, axis=0)
    h_rep = np.repeat(val_pairs["hist_norm"][:n_c], n_cond_dv_samples, axis=0)
    c_rep = np.repeat(val_pairs["ctx_norm"][:n_c], n_cond_dv_samples, axis=0)
    pm_rep = np.repeat(val_pairs["prev_mid"][:n_c], n_cond_dv_samples, axis=0)
    multi_raw = step_fn(s_rep, f_rep, h_rep, c_rep, rng)
    multi_proj, _, _ = project_target(multi_raw, prev_mid=pm_rep)
    vols = multi_proj[:, 20:40].reshape(n_c, n_cond_dv_samples, 20)
    cond_dv_var = np.mean(np.var(vols, axis=1), axis=0)

    return {
        **ckpt.to_dict(),
        "one_step_projection_rate": step_stats.projection_rate,
        "one_step_invalid_rate": step_stats.invalid_book_rate,
        "rollout_projection_rate": roll.projection_stats.projection_rate,
        "rollout_invalid_rate": roll.projection_stats.invalid_book_rate,
        "cond_dv_var_ask_1": float(cond_dv_var[0]),
        "cond_dv_var_bid_1": float(cond_dv_var[10]),
        "cond_dv_var_mean_20": float(cond_dv_var.mean()),
    }


def _check_failure_signs(w_dist: float, val_res: dict) -> list[str]:
    flags: list[str] = []
    if not math.isfinite(w_dist) or abs(w_dist) > 1e3:
        flags.append(f"critic_exploding(w_dist={w_dist:.3g})")
    elif abs(w_dist) < 1e-4:
        flags.append(f"critic_collapsed(w_dist={w_dist:.3g})")
    p0 = val_res["p_zero_gen"]
    if p0 < 0.05 or p0 > 0.98:
        flags.append(f"p_zero_stuck({p0:.3f} -> try categorical_dm)")
    if val_res["rollout_projection_rate"] > 0.02:
        flags.append(f"high_projection_rate({val_res['rollout_projection_rate']:.4f} > 0.02)")
    return flags


def _default_run_id(tcfg: TrainConfig) -> str:
    """Build a self-describing run directory name including config name, split, seed, and active overrides."""
    ts = f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    if tcfg.config_name:
        tokens = set(tcfg.config_name.split("_"))
        parts = [tcfg.config_name]
        if tcfg.res not in tokens:
            parts.append(tcfg.res)
        if tcfg.cond_noise_std > 0.0:
            cn_tag = f"cn{tcfg.cond_noise_std:g}".replace(".", "p")
            if cn_tag not in tokens:
                parts.append(cn_tag)
        if tcfg.discrete_flow and "flowfix" not in tokens:
            parts.append("flowfix")
        parts.extend([f"split{tcfg.split}", f"s{tcfg.seed}", ts])
        return "_".join(parts)

    tags: list[str] = []
    if not tcfg.model.use_history:
        tags.append("markov")
    if not tcfg.model.use_context:
        tags.append("noctx")
    if not tcfg.model.use_flow:
        tags.append("noflow")
    if tcfg.model.regime_dim > 0:
        tags.append("ganr")
    if tcfg.model.categorical_dm:
        tags.append("catdm")
    if tcfg.cond_noise_std > 0.0:
        cn_tag = f"{tcfg.cond_noise_std:g}".replace(".", "p")
        tags.append(f"cn{cn_tag}")
    if tcfg.discrete_flow:
        tags.append("flowfix")
    suffix = ("_" + "_".join(tags)) if tags else ""
    return f"split{tcfg.split}_{tcfg.res}_s{tcfg.seed}{suffix}_{ts}"


def _apply_condition_noise(
    state: torch.Tensor,
    flow: torch.Tensor,
    history: torch.Tensor | None,
    std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Perturb normalised state/flow/history inputs during training without mutating batch tensors."""
    if std <= 0.0:
        return state, flow, history
    s_n = state + torch.randn_like(state) * std
    f_n = flow + torch.randn_like(flow) * std
    h_n = (history + torch.randn_like(history) * std) if history is not None else None
    return s_n, f_n, h_n


def train(
    tcfg: TrainConfig,
    *,
    resume: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Run WGAN-GP training for `tcfg.max_steps` generator steps and return run summary."""
    _seed_everything(tcfg.seed)
    device = select_device(tcfg.device)

    if out_dir is None and tcfg.run_id is None and resume is not None:
        # Resume continues in the checkpoint's run folder (keeps best.pt, metrics.jsonl, transform.json).
        out_dir = Path(resume).resolve().parent
    run_id = tcfg.run_id or (Path(out_dir).name if out_dir is not None else _default_run_id(tcfg))
    run_dir = (cfg.OUT_DIR / "lobgan" / "runs" / run_id) if out_dir is None else Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(tcfg.to_dict(), sort_keys=False))

    days = cfg.available_days()
    sp = cfg.split_days(tcfg.split, days)
    w = cfg.block_steps(tcfg.res)

    print(
        f"[train] run={run_id} device={device} split={tcfg.split} res={tcfg.res} "
        f"train={len(sp['train'])}d val={len(sp['val'])}d steps={tcfg.max_steps}"
    )

    tf_path = run_dir / "transform.json"
    if resume is not None and tf_path.is_file():
        tf = GANTransform.load(tf_path)
    else:
        tf = GANTransform.fit_days(sp["train"], res=tcfg.res, split=tcfg.split)
        tf = dataclasses.replace(tf, discrete_flow=tcfg.discrete_flow)
        tf.save(tf_path)

    t_load = time.perf_counter()
    train_arrs = [load_day_arrays(d, tcfg.res, tf) for d in sp["train"]]
    val_arrs = [load_day_arrays(d, tcfg.res, tf) for d in sp["val"]]
    bank = VectorisedPairBank(
        train_arrs,
        tf,
        history_steps=w,
        dequantise=tcfg.dequantise,
        seed=tcfg.seed,
    )
    val_pairs = sample_fixed_pairs(val_arrs, n_pairs=tcfg.n_val_pairs, history_steps=w, seed=tcfg.val_seed)
    val_starts = sample_rollout_starts(
        val_arrs, n_starts=tcfg.n_val_rollouts, horizon_steps=w, res=tcfg.res, seed=tcfg.val_seed + 1
    )
    print(f"[train] loaded {len(bank):,} train pairs in {time.perf_counter() - t_load:.1f}s")

    model = LOBGAN(tcfg.model, dm_mean=tf.dm_mean, dm_std=tf.dm_std).to(device)
    ema = GeneratorEMA(model, decay=tcfg.ema_decay).to(device)
    pcounts = model.parameter_counts()
    print(
        f"[train] params: history_gru={pcounts['history_gru']:,} gen={pcounts['generator']:,} "
        f"critic={pcounts['critic']:,} total={pcounts['total']:,}"
    )

    # Critic optimiser owns Critic + shared HistoryEncoder; Generator optimiser owns Generator.
    d_params = list(model.critic.parameters())
    if model.history_encoder is not None:
        d_params += list(model.history_encoder.parameters())
    opt_d = torch.optim.Adam(d_params, lr=tcfg.lr, betas=tcfg.betas)
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=tcfg.lr, betas=tcfg.betas)

    start_step = 0
    best_score = float("inf")
    best_step = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt_d.load_state_dict(ckpt["opt_d"])
        opt_g.load_state_dict(ckpt["opt_g"])
        start_step = int(ckpt["step"])
        best_score = float(ckpt.get("best_score", float("inf")))
        best_step = int(ckpt.get("best_step", 0))
        print(f"[train] resumed from {resume} at step {start_step} (best_score={best_score:.4f} @ {best_step})")

    metrics_path = run_dir / "metrics.jsonl"
    use_hist = tcfg.model.use_history
    t_train_start = time.perf_counter()
    t_window = t_train_start
    steps_in_window = 0

    last_d_loss = 0.0
    last_w_dist = 0.0
    last_gp = 0.0
    last_gnorm = 0.0
    last_g_loss = 0.0
    last_val: dict | None = None

    # Log lines go through pbar.write so the bar stays below them.
    pbar = tqdm(
        total=tcfg.max_steps,
        initial=start_step,
        unit="step",
        dynamic_ncols=True,
        smoothing=0.01,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] ETA {eta:%a %H:%M}",
    )
    for step in range(start_step + 1, tcfg.max_steps + 1):
        model.train()

        # --- Critic updates (n_critic = 5 steps per generator step) ---
        d_loss_acc = 0.0
        w_dist_acc = 0.0
        gp_acc = 0.0
        gnorm_acc = 0.0
        for _ in range(tcfg.n_critic):
            batch = bank.sample_batch(tcfg.batch_size, device, include_history=use_hist)
            s = batch["state"]
            f = batch["flow"]
            h = batch["history"]
            c_raw = batch["context"]
            real_y = batch["target"]
            assert s is not None and f is not None and c_raw is not None and real_y is not None

            s, f, h = _apply_condition_noise(s, f, h, tcfg.cond_noise_std)
            cond = model.encode_condition(s, f, h, c_raw, detach_history=False)
            with torch.no_grad():
                fake_y = model.generator(cond.detach(), s, dequantise_cat_dm=tcfg.model.categorical_dm)

            d_real = model.critic(cond, real_y, s)
            d_fake = model.critic(cond, fake_y, s)
            gp, gnorm = compute_gradient_penalty(model.critic, cond, s, real_y, fake_y)

            w_dist = d_real.mean() - d_fake.mean()
            d_loss = -w_dist + tcfg.lambda_gp * gp

            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            d_loss_acc += float(d_loss.item())
            w_dist_acc += float(w_dist.item())
            gp_acc += float(gp.item())
            gnorm_acc += float(gnorm.item())

        last_d_loss = d_loss_acc / tcfg.n_critic
        last_w_dist = w_dist_acc / tcfg.n_critic
        last_gp = gp_acc / tcfg.n_critic
        last_gnorm = gnorm_acc / tcfg.n_critic

        # --- Generator update (1 step) ---
        batch = bank.sample_batch(tcfg.batch_size, device, include_history=use_hist)
        s = batch["state"]
        f = batch["flow"]
        h = batch["history"]
        c_raw = batch["context"]
        assert s is not None and f is not None and c_raw is not None

        s, f, h = _apply_condition_noise(s, f, h, tcfg.cond_noise_std)
        # Detach shared history embedding during G step so G cannot sabotage critic's history features
        cond_g = model.encode_condition(s, f, h, c_raw, detach_history=True)
        fake_y = model.generator(cond_g, s, dequantise_cat_dm=tcfg.model.categorical_dm)
        g_loss = -model.critic(cond_g, fake_y, s).mean()

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        ema.update(model)
        last_g_loss = float(g_loss.item())
        steps_in_window += 1
        pbar.update(1)

        if step % tcfg.log_every == 0 or step == 1 or step == tcfg.max_steps:
            now = time.perf_counter()
            sps = steps_in_window / max(now - t_window, 1e-9)
            pbar.write(
                f"  step {step:6d}/{tcfg.max_steps} | {sps:6.2f} gen_step/s | "
                f"W={last_w_dist:+.4f} D={last_d_loss:+.4f} GP={last_gp:.4f} |g|={last_gnorm:.3f} G={last_g_loss:+.4f}"
            )
            t_window = now
            steps_in_window = 0

        if step % tcfg.eval_every == 0 or step == tcfg.max_steps:
            t_ev = time.perf_counter()
            val_res = evaluate_validation(
                ema,
                tf,
                res=tcfg.res,
                device=device,
                val_pairs=val_pairs,
                val_starts=val_starts,
                seed=tcfg.val_seed,
                n_cond_dv_contexts=tcfg.val_cond_dv_contexts,
                n_cond_dv_samples=tcfg.val_cond_dv_samples,
            )
            ev_s = time.perf_counter() - t_ev
            last_val = val_res
            flags = _check_failure_signs(last_w_dist, val_res)
            score = val_res["score"]
            is_best = score < best_score
            if is_best:
                best_score = score
                best_step = step

            record = {
                "step": step,
                "wall_s": round(time.perf_counter() - t_train_start, 2),
                "eval_s": round(ev_s, 2),
                "w_dist": last_w_dist,
                "d_loss": last_d_loss,
                "gp": last_gp,
                "grad_norm": last_gnorm,
                "g_loss": last_g_loss,
                "is_best": is_best,
                "failure_flags": flags,
                "val": val_res,
            }
            with metrics_path.open("a") as fp:
                fp.write(json.dumps(record) + "\n")

            flag_str = f" FLAGS={flags}" if flags else ""
            star = " *BEST*" if is_best else ""
            pbar.write(
                f"  [val @ {step:6d}] score={score:.4f}{star} "
                f"(dm_ks={val_res['one_step_ks']['dm']:.4f}, sp_ks={val_res['one_step_ks']['spread']:.4f}, "
                f"p0={val_res['p_zero_gen']:.3f}/{val_res['p_zero_real']:.3f}, "
                f"64s_ret_ks={val_res['ks_64s_return']:.4f}, proj={val_res['rollout_projection_rate']:.4f}) "
                f"({ev_s:.1f}s){flag_str}"
            )

            ckpt_payload = {
                "step": step,
                "best_score": best_score,
                "best_step": best_step,
                "config": tcfg.to_dict(),
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt_d": opt_d.state_dict(),
                "opt_g": opt_g.state_dict(),
            }
            torch.save(ckpt_payload, run_dir / "last.pt")
            if is_best:
                torch.save(ckpt_payload, run_dir / "best.pt")

    pbar.close()
    total_s = time.perf_counter() - t_train_start
    completed = tcfg.max_steps - start_step
    avg_sps = completed / max(total_s, 1e-9)
    summary = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": str(device),
        "completed_steps": completed,
        "total_wall_s": round(total_s, 2),
        "avg_gen_steps_per_s": round(avg_sps, 3),
        "best_score": best_score,
        "best_step": best_step,
        "parameter_counts": pcounts,
        "last_val": last_val,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[train] finished {completed} steps in {total_s:.1f}s ({avg_sps:.2f} gen_step/s) | "
        f"best_score={best_score:.4f} @ step {best_step} | dir={run_dir}"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LOB GAN with WGAN-GP and EMA.")
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config (e.g. configs/sample6m_2s.yaml)")
    p.add_argument("--split", type=str, default=None, help="Override split (A, B0..B3, C)")
    p.add_argument("--res", type=str, default=None, choices=tuple(cfg.RESOLUTIONS), help="Override resolution (2s|1s|0p5s)")
    p.add_argument("--run-id", type=str, default=None, help="Override run directory name")
    p.add_argument("--seed", type=int, default=None, help="Override random seed")
    p.add_argument("--device", type=str, default=None, help="Override device (auto|cpu|mps|cuda)")
    p.add_argument("--max-steps", type=int, default=None, help="Override total generator steps")
    p.add_argument("--eval-every", type=int, default=None, help="Override validation frequency")
    p.add_argument("--log-every", type=int, default=None, help="Override console log frequency")
    p.add_argument("--cond-noise-std", type=float, default=None, help="Override Gaussian noise std on training conditions")
    p.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint (.pt)")
    p.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tcfg = TrainConfig.from_yaml(args.config)
    if args.split is not None:
        tcfg.split = args.split
    if args.res is not None:
        tcfg.res = args.res
    if args.run_id is not None:
        tcfg.run_id = args.run_id
    if args.seed is not None:
        tcfg.seed = args.seed
    if args.device is not None:
        tcfg.device = args.device
    if args.max_steps is not None:
        tcfg.max_steps = args.max_steps
    if args.eval_every is not None:
        tcfg.eval_every = args.eval_every
    if args.log_every is not None:
        tcfg.log_every = args.log_every
    if args.cond_noise_std is not None:
        tcfg.cond_noise_std = args.cond_noise_std
    train(tcfg, resume=args.resume, out_dir=args.out_dir)
