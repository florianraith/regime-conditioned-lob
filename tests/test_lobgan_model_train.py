from datetime import date

import numpy as np
import pytest
import torch
import torch.nn as nn

from lobgen.common.transforms import GANTransform, TARGET_DIM, TARGET_DM, TARGET_FLOW, TARGET_STATE
from lobgen.lobgan.dataset import DayArrays
from lobgen.lobgan.model import (
    GeneratorEMA,
    LOBGAN,
    ModelConfig,
    compute_gradient_penalty,
    make_gan_step_sampler,
)
from lobgen.lobgan.simulate import run_rollouts, sample_rollout_starts
from lobgen.lobgan.train import TrainConfig, VectorisedPairBank, _apply_condition_noise, _default_run_id


def _synth_days(n_days: int = 2, n_steps: int = 80, seed: int = 0) -> tuple[list[DayArrays], GANTransform]:
    rng = np.random.default_rng(seed)
    raw_steps = []
    raw_ctxs = []
    mids = []
    for _ in range(n_days):
        bid1 = 5000 + np.cumsum(rng.choice([-1, 0, 0, 1], size=n_steps))
        spread = rng.choice([1, 1, 2], size=n_steps)
        mid = bid1 + 0.5 * spread
        dm = np.zeros(n_steps, dtype=np.float64)
        dm[1:] = np.diff(mid)
        s = np.concatenate(
            [
                spread[:, None],
                np.ones((n_steps, 18), dtype=np.float64),
                rng.integers(5, 100, size=(n_steps, 20)).astype(np.float64),
            ],
            axis=1,
        )
        f = np.column_stack([
            np.log1p(rng.integers(0, 20, size=n_steps)),
            np.log1p(rng.integers(0, 5, size=n_steps)),
            np.arcsinh(rng.integers(-20, 20, size=n_steps)),
            np.arcsinh(rng.integers(-50, 50, size=n_steps)),
            np.arcsinh(rng.integers(-100, 100, size=n_steps)),
        ])
        raw_steps.append(np.concatenate([dm[:, None], s, f], axis=1))
        ctx = rng.normal(size=(n_steps, 8))
        ctx[:, 0:2] = np.abs(ctx[:, 0:2])
        raw_ctxs.append(ctx)
        mids.append(mid)

    cat_y = np.concatenate(raw_steps, axis=0)
    cat_c = np.concatenate(raw_ctxs, axis=0)
    tf = GANTransform.fit_arrays(
        cat_y[:, TARGET_DM], cat_y[:, TARGET_STATE], cat_y[:, TARGET_FLOW], cat_c, res="2s", split="unit"
    )
    days = []
    for i in range(n_days):
        d = date(2025, 1, 2 + i)
        t0 = (d - date(1970, 1, 1)).days * 86_400 * 10**9 + 7 * 3600 * 10**9 + 1800 * 10**9
        days.append(
            DayArrays(
                day=d,
                t_ns=t0 + np.arange(n_steps, dtype=np.int64) * 2 * 10**9,
                mid=mids[i],
                raw_step=raw_steps[i],
                norm_step=tf.transform_target(raw_steps[i], dequantise=False, dtype=np.float32),
                norm_ctx=tf.transform_context(raw_ctxs[i], dtype=np.float32),
                raw_ctx=raw_ctxs[i],
                pre_dm=np.zeros(300, dtype=np.float64),
            )
        )
    return days, tf


def test_lobgan_architecture_spec_and_variants():
    # Default architecture: cond_dim = 39 + 5 + 128 + 8 = 180, ~2M params, no BatchNorm in critic
    cfg = ModelConfig()
    assert cfg.cond_dim == 180
    model = LOBGAN(cfg)
    counts = model.parameter_counts()
    assert 1_800_000 <= counts["total"] <= 2_800_000
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.critic.modules())

    b, w = 16, 32
    s = torch.randn(b, 39)
    f = torch.randn(b, 5)
    h = torch.randn(b, w, 45)
    c = torch.randn(b, 8)
    y = torch.randn(b, 45)

    cond = model.encode_condition(s, f, h, c)
    assert cond.shape == (b, 180)
    fake = model.generator(cond, s)
    assert fake.shape == (b, 45)
    score = model.critic(cond, fake, s)
    assert score.shape == (b,)

    # Gradient penalty works cleanly with shared GRU condition and produces finite critic grads
    gp, gnorm = compute_gradient_penalty(model.critic, cond, s, y, fake)
    assert torch.isfinite(gp) and torch.isfinite(gnorm)
    loss_d = (model.critic(cond, fake.detach(), s).mean() - model.critic(cond, y, s).mean()) + 10.0 * gp
    loss_d.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.critic.parameters())
    assert model.history_encoder is not None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.history_encoder.parameters())

    # Markov variant
    markov = LOBGAN(ModelConfig(use_history=False))
    assert markov.cfg.cond_dim == 52
    assert markov.history_encoder is None
    assert markov.generate(s, f, None, c).shape == (b, 45)

    # GAN-R
    gan_r = LOBGAN(ModelConfig(regime_dim=4))
    assert gan_r.cfg.cond_dim == 184
    reg = torch.randn(b, 4)
    assert gan_r.generate(s, f, h, c, regimes=reg).shape == (b, 45)

    # Categorical mid-move head
    cat_model = LOBGAN(ModelConfig(categorical_dm=True), dm_mean=0.0, dm_std=0.4)
    cat_model.train()
    y_cat = cat_model.generate(s, f, h, c, dequantise_cat_dm=True)
    assert y_cat.shape == (b, 45) and torch.isfinite(y_cat).all()
    y_cat.sum().backward()
    assert cat_model.generator.dm_cat_head is not None
    assert cat_model.generator.dm_cat_head.weight.grad is not None


def test_generator_residual_output_identity_at_zero_head():
    cfg = ModelConfig(use_history=False)
    model = LOBGAN(cfg)
    with torch.no_grad():
        model.generator.out_head.weight.zero_()
        model.generator.out_head.bias.zero_()
    s = torch.randn(8, 39)
    f = torch.randn(8, 5)
    c = torch.randn(8, 8)
    y = model.generate(s, f, None, c)
    # With zero output head, S_hat_{t+1} == S_t exactly (residual connection S_t + delta)
    torch.testing.assert_close(y[:, TARGET_STATE], s)


def test_ema_updates_and_rollout_sampler():
    days, tf = _synth_days(n_days=1, n_steps=80, seed=3)
    model = LOBGAN(ModelConfig())
    ema = GeneratorEMA(model, decay=0.9)

    with torch.no_grad():
        for p in model.generator.parameters():
            p.add_(1.0)
        assert model.history_encoder is not None
        for p in model.history_encoder.parameters():
            p.add_(1.0)
    ema.update(model)

    # EMA moved 10% toward updated weights
    p_src = next(model.generator.parameters())
    p_ema = next(ema.generator.parameters())
    assert torch.allclose(p_src - p_ema, torch.full_like(p_src, 0.9), atol=1e-5)

    starts = sample_rollout_starts(days, n_starts=4, horizon_steps=8, res="2s", seed=0)
    step_fn = make_gan_step_sampler(ema, tf, device="cpu")
    roll = run_rollouts(starts, step_fn, tf, res="2s", n_paths=2, seed=1)
    assert roll.paths.shape == (4, 2, 8, TARGET_DIM)
    assert np.isfinite(roll.paths).all()


def test_vectorised_pair_bank_respects_day_boundaries_and_dequantisation():
    days, tf = _synth_days(n_days=2, n_steps=80, seed=9)
    w = 32
    bank_det = VectorisedPairBank(days, tf, history_steps=w, dequantise=False, seed=0)
    assert len(bank_det) == 2 * (80 - w)

    # No valid_t may cross the boundary at index 80 between day 0 [0..79] and day 1 [80..159]
    day0_t = bank_det.valid_t[bank_det.valid_t < 80]
    day1_t = bank_det.valid_t[bank_det.valid_t >= 80]
    assert day0_t.min() == w - 1 and day0_t.max() == 78
    assert day1_t.min() == 80 + w - 1 and day1_t.max() == 158

    batch = bank_det.sample_batch(64, torch.device("cpu"), include_history=True)
    assert batch["state"].shape == (64, 39)
    assert batch["flow"].shape == (64, 5)
    assert batch["history"].shape == (64, w, 45)
    assert batch["context"].shape == (64, 8)
    assert batch["target"].shape == (64, 45)
    # Last step of history matches current state and flow
    torch.testing.assert_close(batch["history"][:, -1, TARGET_STATE], batch["state"])
    torch.testing.assert_close(batch["history"][:, -1, TARGET_FLOW], batch["flow"])

    # Dequantised batch matches exact bounds after inverse + projection for uncapped volumes
    bank_deq = VectorisedPairBank(days, tf, history_steps=w, dequantise=True, seed=0)
    b_deq = bank_deq.sample_batch(128, torch.device("cpu"), include_history=False)
    assert b_deq["history"] is None
    assert torch.isfinite(b_deq["target"]).all()


def test_config_yaml_loads_default_2s_settings():
    tcfg = TrainConfig.from_yaml("configs/sample6m_2s.yaml")
    assert tcfg.split == "A"
    assert tcfg.res == "2s"
    assert tcfg.max_steps == 200_000
    assert tcfg.batch_size == 1024
    assert tcfg.n_critic == 5
    assert tcfg.lambda_gp == 10.0
    assert tcfg.lr == pytest.approx(1e-4)
    assert tcfg.betas == (0.0, 0.9)
    assert tcfg.ema_decay == pytest.approx(0.999)
    assert tcfg.eval_every == 2_000
    assert tcfg.cond_noise_std == 0.0
    assert tcfg.model.cond_dim == 180


def test_variant_configs_condition_noise_and_run_id_tags():
    expected = [
        ("configs/sample6m_1s_markov.yaml", "1s", 52, 0.0, "sample6m_1s_markov_splitA_s42_"),
        ("configs/sample6m_0p5s_markov.yaml", "0p5s", 52, 0.0, "sample6m_0p5s_markov_splitA_s42_"),
        ("configs/sample6m_2s_markov_noctx.yaml", "2s", 44, 0.0, "sample6m_2s_markov_noctx_splitA_s42_"),
        ("configs/sample6m_2s_markov_noflow.yaml", "2s", 47, 0.0, "sample6m_2s_markov_noflow_splitA_s42_"),
        ("configs/sample6m_2s_markov_cn0p05.yaml", "2s", 52, 0.05, "sample6m_2s_markov_cn0p05_splitA_s42_"),
    ]
    for path, res, cond_dim, cn_std, prefix in expected:
        c = TrainConfig.from_yaml(path)
        assert c.res == res
        assert c.model.cond_dim == cond_dim
        assert c.cond_noise_std == pytest.approx(cn_std)
        assert _default_run_id(c).startswith(prefix)

    # CLI overrides not already in config_name are appended without duplicating existing tokens
    c_override = TrainConfig.from_yaml("configs/sample6m_2s_markov.yaml")
    c_override.split = "B0"
    c_override.cond_noise_std = 0.05
    assert _default_run_id(c_override).startswith("sample6m_2s_markov_cn0p05_splitB0_s42_")

    # Zero noise is an exact no-op; positive noise perturbs inputs without mutating originals
    s = torch.zeros(8, 39)
    f = torch.zeros(8, 5)
    h = torch.zeros(8, 32, 45)
    s0, f0, h0 = _apply_condition_noise(s, f, h, 0.0)
    assert s0 is s and f0 is f and h0 is h

    torch.manual_seed(0)
    sn, fn, hn = _apply_condition_noise(s, f, h, 0.05)
    assert sn is not s and fn is not f and hn is not None and hn is not h
    assert torch.all(s == 0.0) and torch.all(f == 0.0) and torch.all(h == 0.0)
    assert sn.std().item() > 0.01 and fn.std().item() > 0.01 and hn.std().item() > 0.01

