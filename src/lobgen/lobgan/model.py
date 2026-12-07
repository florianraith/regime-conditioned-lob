"""LOB GAN networks (Generator, Critic, shared History GRU), EMA and fp32 WGAN-GP penalty.

Architecture:
  - HistoryEncoder: 1-layer GRU (hidden 128) over the last 64 s of [dm, S, F], shared by G and D.
  - Condition c_t:  [S_t (39), F_t (5), H_t (128), context (8)] (+ optional 4-d regimes for GAN-R).
  - Generator:      condition MLP (256 -> 256, LayerNorm, SiLU), noise z ~ N(0, I_32),
                    concat -> 4 x [Linear 512, LayerNorm, SiLU] residual blocks -> Linear -> 45,
                    with residual state output S_hat_{t+1} = S_t + delta.
  - Critic:         input [c, y, y_S - c_S] -> 4 x [Linear 512, LeakyReLU 0.2] -> 1 (no batch-norm).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lobgen.common.context import CONTEXT_DIM
from lobgen.common.transforms import (
    FLOW_DIM,
    GANTransform,
    STATE_DIM,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_STATE,
    discretise_flow,
)

# Categorical mid-move support: {-3, ..., +3} half-ticks in ticks
CATEGORICAL_DM_TICKS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters defining the LOB GAN architecture and ablation flags."""

    state_dim: int = STATE_DIM
    flow_dim: int = FLOW_DIM
    context_dim: int = CONTEXT_DIM
    target_dim: int = TARGET_DIM

    history_hidden: int = 128
    cond_hidden: int = 256
    noise_dim: int = 32
    gen_hidden: int = 512
    gen_blocks: int = 4
    critic_hidden: int = 512
    critic_blocks: int = 4
    critic_slope: float = 0.2

    # Variants & ablations
    use_history: bool = True  # False -> Markov variant (Cont et al. 2023)
    use_flow: bool = True
    use_context: bool = True
    regime_dim: int = 0  # 4 for GAN-R
    categorical_dm: bool = False  # categorical mid-move fallback if P(dm = 0) collapses
    gumbel_tau: float = 1.0

    @property
    def cond_dim(self) -> int:
        dim = self.state_dim
        if self.use_flow:
            dim += self.flow_dim
        if self.use_history:
            dim += self.history_hidden
        if self.use_context:
            dim += self.context_dim
        if self.regime_dim > 0:
            dim += self.regime_dim
        return dim

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})


class HistoryEncoder(nn.Module):
    """1-layer GRU (hidden 128) compressing the last 64 s of [dm, S, F]. Shared by G and D."""

    def __init__(self, input_dim: int = TARGET_DIM, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # history: (B, W, 45) -> last hidden state (B, hidden_dim)
        _, h_n = self.gru(history)
        return h_n[-1]


class _ResidualMLPBlock(nn.Module):
    """Residual block: x + SiLU(LayerNorm(Linear(x)))."""

    def __init__(self, width: int):
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.linear(x)))


class Generator(nn.Module):
    """Conditional generator G(c, z) -> Y_{t+1} (45) with residual state output S_hat = S_t + delta."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        dm_mean: float = 0.0,
        dm_std: float = 1.0,
    ):
        super().__init__()
        self.cfg = cfg
        self.dm_mean = float(dm_mean)
        self.dm_std = float(dm_std)

        self.cond_mlp = nn.Sequential(
            nn.Linear(cfg.cond_dim, cfg.cond_hidden),
            nn.LayerNorm(cfg.cond_hidden),
            nn.SiLU(),
            nn.Linear(cfg.cond_hidden, cfg.cond_hidden),
            nn.LayerNorm(cfg.cond_hidden),
            nn.SiLU(),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(cfg.cond_hidden + cfg.noise_dim, cfg.gen_hidden),
            nn.LayerNorm(cfg.gen_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_ResidualMLPBlock(cfg.gen_hidden) for _ in range(cfg.gen_blocks)])
        self.out_head = nn.Linear(cfg.gen_hidden, cfg.target_dim)

        if cfg.categorical_dm:
            grid = torch.tensor(CATEGORICAL_DM_TICKS, dtype=torch.float32)
            grid_norm = (grid - self.dm_mean) / self.dm_std
            self.register_buffer("dm_grid_norm", grid_norm)
            self.dm_cat_head = nn.Linear(cfg.gen_hidden, len(CATEGORICAL_DM_TICKS))
        else:
            self.dm_cat_head = None

    def forward(
        self,
        cond: torch.Tensor,
        state: torch.Tensor,
        z: torch.Tensor | None = None,
        *,
        dequantise_cat_dm: bool = False,
    ) -> torch.Tensor:
        """Generate normalised 45-d next step Y_{t+1} = [dm, S_t + delta_S, F]."""
        if z is None:
            z = torch.randn(cond.shape[0], self.cfg.noise_dim, device=cond.device, dtype=cond.dtype)
        h_c = self.cond_mlp(cond)
        h = self.in_proj(torch.cat([h_c, z], dim=-1))
        for block in self.blocks:
            h = block(h)
        raw_out = self.out_head(h)

        if self.dm_cat_head is not None:
            logits = self.dm_cat_head(h)
            if self.training:
                probs = F.gumbel_softmax(logits, tau=self.cfg.gumbel_tau, hard=True, dim=-1)
            else:
                idx = torch.distributions.Categorical(logits=logits).sample()
                probs = F.one_hot(idx, num_classes=logits.shape[-1]).to(dtype=cond.dtype)
            dm_out = (probs @ self.dm_grid_norm.to(dtype=cond.dtype)).unsqueeze(-1)
            if dequantise_cat_dm:
                # Match training target dequantisation U(-0.25, 0.25) ticks so critic cannot split discrete vs continuous
                dm_out = dm_out + (torch.rand_like(dm_out) * 0.5 - 0.25) / self.dm_std
        else:
            dm_out = raw_out[:, TARGET_DM : TARGET_DM + 1]

        state_out = state + raw_out[:, TARGET_STATE]
        flow_out = raw_out[:, TARGET_FLOW]
        return torch.cat([dm_out, state_out, flow_out], dim=-1)


class Critic(nn.Module):
    """Wasserstein critic D(c, y) taking [c, y, y_S - c_S] -> scalar score. No batch-norm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.cond_dim + cfg.target_dim + cfg.state_dim
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(cfg.critic_blocks):
            layers.append(nn.Linear(cur, cfg.critic_hidden))
            layers.append(nn.LeakyReLU(cfg.critic_slope, inplace=True))
            cur = cfg.critic_hidden
        layers.append(nn.Linear(cur, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, cond: torch.Tensor, target: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        delta_s = target[:, TARGET_STATE] - state
        x = torch.cat([cond, target, delta_s], dim=-1)
        # Output layer as an elementwise product: on MPS, backprop from .mean()/.sum() through a
        # Linear(H, 1) matmul gets a stride 0 gradient, and MPS then returns wrong rows (torch 2.13 to 2.15).
        head = self.net[-1]
        return (self.net[:-1](x) * head.weight).sum(-1) + head.bias


class LOBGAN(nn.Module):
    """Container holding the shared HistoryEncoder, Generator, and Critic."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        dm_mean: float = 0.0,
        dm_std: float = 1.0,
    ):
        super().__init__()
        self.cfg = cfg
        self.history_encoder: HistoryEncoder | None = (
            HistoryEncoder(cfg.target_dim, cfg.history_hidden) if cfg.use_history else None
        )
        self.generator = Generator(cfg, dm_mean=dm_mean, dm_std=dm_std)
        self.critic = Critic(cfg)

    def encode_condition(
        self,
        state: torch.Tensor,
        flow: torch.Tensor,
        history: torch.Tensor | None,
        context: torch.Tensor,
        *,
        regimes: torch.Tensor | None = None,
        detach_history: bool = False,
    ) -> torch.Tensor:
        """Assemble condition vector c_t = [S_t, F_t, H_t, context (, regimes)]."""
        parts: list[torch.Tensor] = [state]
        if self.cfg.use_flow:
            parts.append(flow)
        if self.cfg.use_history:
            if history is None or self.history_encoder is None:
                raise ValueError("history tensor is required when use_history=True")
            h_emb = self.history_encoder(history)
            if detach_history:
                h_emb = h_emb.detach()
            parts.append(h_emb)
        if self.cfg.use_context:
            parts.append(context)
        if self.cfg.regime_dim > 0:
            if regimes is None:
                raise ValueError(f"regimes tensor of dim {self.cfg.regime_dim} is required")
            parts.append(regimes)
        return torch.cat(parts, dim=-1)

    def generate(
        self,
        state: torch.Tensor,
        flow: torch.Tensor,
        history: torch.Tensor | None,
        context: torch.Tensor,
        *,
        regimes: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        detach_history: bool = False,
        dequantise_cat_dm: bool = False,
    ) -> torch.Tensor:
        cond = self.encode_condition(
            state, flow, history, context, regimes=regimes, detach_history=detach_history
        )
        return self.generator(cond, state, z=z, dequantise_cat_dm=dequantise_cat_dm)

    def parameter_counts(self) -> dict[str, int]:
        n_hist = sum(p.numel() for p in self.history_encoder.parameters()) if self.history_encoder else 0
        n_gen = sum(p.numel() for p in self.generator.parameters())
        n_crit = sum(p.numel() for p in self.critic.parameters())
        return {
            "history_gru": n_hist,
            "generator": n_gen,
            "critic": n_crit,
            "total": n_hist + n_gen + n_crit,
        }


class GeneratorEMA:
    """Exponential moving average (decay=0.999) of Generator + shared HistoryEncoder for eval & simulation."""

    def __init__(self, model: LOBGAN, decay: float = 0.999):
        self.decay = float(decay)
        self.cfg = model.cfg
        self.generator = copy.deepcopy(model.generator).eval()
        self.history_encoder = (
            copy.deepcopy(model.history_encoder).eval() if model.history_encoder is not None else None
        )
        for p in self.generator.parameters():
            p.requires_grad_(False)
        if self.history_encoder is not None:
            for p in self.history_encoder.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: LOBGAN) -> None:
        ema_ps = list(self.generator.parameters())
        src_ps = list(model.generator.parameters())
        if self.history_encoder is not None and model.history_encoder is not None:
            ema_ps += list(self.history_encoder.parameters())
            src_ps += list(model.history_encoder.parameters())
        if len(ema_ps) != len(src_ps):
            raise ValueError("EMA and model parameter lists differ in length")
        # One fused kernel launch per tensor group instead of two per parameter: ema += (1 - d) * (src - ema)
        torch._foreach_lerp_(ema_ps, [p.detach() for p in src_ps], 1.0 - self.decay)

    def to(self, device: torch.device | str) -> GeneratorEMA:
        self.generator.to(device)
        if self.history_encoder is not None:
            self.history_encoder.to(device)
        return self

    @torch.no_grad()
    def generate(
        self,
        state: torch.Tensor,
        flow: torch.Tensor,
        history: torch.Tensor | None,
        context: torch.Tensor,
        *,
        regimes: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.generator.eval()
        parts: list[torch.Tensor] = [state]
        if self.cfg.use_flow:
            parts.append(flow)
        if self.cfg.use_history:
            if history is None or self.history_encoder is None:
                raise ValueError("history tensor is required when use_history=True")
            self.history_encoder.eval()
            parts.append(self.history_encoder(history))
        if self.cfg.use_context:
            parts.append(context)
        if self.cfg.regime_dim > 0:
            if regimes is None:
                raise ValueError("regimes tensor required")
            parts.append(regimes)
        cond = torch.cat(parts, dim=-1)
        return self.generator(cond, state, z=z, dequantise_cat_dm=False)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "generator": self.generator.state_dict(),
            "history_encoder": self.history_encoder.state_dict() if self.history_encoder is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state["decay"])
        self.generator.load_state_dict(state["generator"])
        if self.history_encoder is not None and state.get("history_encoder") is not None:
            self.history_encoder.load_state_dict(state["history_encoder"])


def compute_gradient_penalty(
    critic: Critic,
    cond: torch.Tensor,
    state: torch.Tensor,
    real_y: torch.Tensor,
    fake_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """WGAN-GP gradient penalty computed strictly in fp32.

    Detaches `cond` and `state` so second-order gradients differentiate only through the critic MLP
    with respect to interpolated `y_hat` (never triggering unsupported cuDNN GRU double-backward).

    Returns (gp_loss, mean_grad_norm).
    """
    device_type = real_y.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        c_f = cond.detach().float()
        s_f = state.detach().float()
        real_f = real_y.detach().float()
        fake_f = fake_y.detach().float()

        alpha = torch.rand(real_f.shape[0], 1, device=real_f.device, dtype=torch.float32)
        y_hat = (alpha * real_f + (1.0 - alpha) * fake_f).requires_grad_(True)
        d_hat = critic(c_f, y_hat, s_f)

        grads = torch.autograd.grad(
            outputs=d_hat.sum(),
            inputs=y_hat,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        grad_norm = torch.sqrt(torch.sum(grads * grads, dim=1) + 1e-12)
        gp = ((grad_norm - 1.0) ** 2).mean()
        return gp, grad_norm.detach().mean()


def make_gan_step_sampler(
    ema: GeneratorEMA,
    transform: GANTransform,
    device: torch.device | str,
    *,
    batch_size: int = 4096,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.random.Generator], np.ndarray]:
    """Wrap an EMA generator into the numpy `StepSamplerFn` expected by `simulate.run_rollouts`."""
    dev = torch.device(device)
    noise_dim = ema.cfg.noise_dim

    @torch.no_grad()
    def _sample(
        state_norm: np.ndarray,
        flow_norm: np.ndarray,
        hist_norm: np.ndarray,
        ctx_norm: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n = len(state_norm)
        out_norm = np.empty((n, TARGET_DIM), dtype=np.float32)
        for i0 in range(0, n, batch_size):
            i1 = min(i0 + batch_size, n)
            s_t = torch.from_numpy(np.ascontiguousarray(state_norm[i0:i1], dtype=np.float32)).to(dev)
            f_t = torch.from_numpy(np.ascontiguousarray(flow_norm[i0:i1], dtype=np.float32)).to(dev)
            h_t = (
                torch.from_numpy(np.ascontiguousarray(hist_norm[i0:i1], dtype=np.float32)).to(dev)
                if ema.cfg.use_history
                else None
            )
            c_t = torch.from_numpy(np.ascontiguousarray(ctx_norm[i0:i1], dtype=np.float32)).to(dev)
            z_np = rng.standard_normal((i1 - i0, noise_dim)).astype(np.float32)
            z_t = torch.from_numpy(z_np).to(dev)
            y_t = ema.generate(s_t, f_t, h_t, c_t, z=z_t)
            out_norm[i0:i1] = y_t.cpu().numpy()
        out = transform.inverse_target(out_norm)
        if transform.discrete_flow:
            out[..., TARGET_FLOW] = discretise_flow(out[..., TARGET_FLOW])
        return out

    return _sample
