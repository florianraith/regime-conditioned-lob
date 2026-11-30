from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

from lobgen.common.metrics import fit_train_quantile_bins
from lobgen.common.transforms import GANTransform, TARGET_DIM, TARGET_DM, TARGET_FLOW, TARGET_STATE, TARGET_VOL
from lobgen.lobgan.baselines import PersistenceBaseline
from lobgen.lobgan.dataset import DayArrays
from lobgen.lobgan.evaluate import (
    build_comparison_markdown,
    compute_block_bootstrap_cis,
    compute_extrapolation_stats,
    evaluate_long_horizon,
    evaluate_microstructure_and_path_shape,
    evaluate_period,
    evaluate_stylized_facts,
    load_ema_checkpoint,
)
from lobgen.lobgan.model import GeneratorEMA, LOBGAN, ModelConfig
from lobgen.lobgan.train import TrainConfig


def _synth_day(day: date, n: int = 320, seed: int = 0) -> tuple[DayArrays, GANTransform]:
    rng = np.random.default_rng(seed)
    bid1 = 5000 + np.cumsum(rng.choice([-1, 0, 0, 0, 1], size=n))
    spread = rng.choice([1, 1, 1, 2], size=n)
    mid = bid1 + 0.5 * spread
    dm = np.zeros(n, dtype=np.float64)
    dm[1:] = np.diff(mid)

    s = np.concatenate(
        [
            spread[:, None],
            np.ones((n, 18), dtype=np.float64),
            rng.integers(5, 150, size=(n, 20)).astype(np.float64),
        ],
        axis=1,
    )
    f = np.column_stack(
        [
            np.log1p(rng.integers(0, 20, size=n)),
            np.log1p(rng.integers(0, 6, size=n)),
            np.arcsinh(rng.integers(-30, 30, size=n)),
            np.arcsinh(rng.integers(-60, 60, size=n)),
            np.arcsinh(rng.integers(-120, 120, size=n)),
        ]
    )
    raw_step = np.concatenate([dm[:, None], s, f], axis=1)
    raw_ctx = rng.normal(size=(n, 8))
    raw_ctx[:, 0:2] = np.abs(raw_ctx[:, 0:2])
    raw_ctx[:, 4] = 0.0
    raw_ctx[:, 5] = 18.0 + rng.normal(scale=2.0, size=n)
    raw_ctx[:, 7] = 1.0

    tf = GANTransform.fit_arrays(
        raw_step[:, TARGET_DM],
        raw_step[:, TARGET_STATE],
        raw_step[:, TARGET_FLOW],
        raw_ctx,
        res="2s",
        split="A",
    )
    t0 = (day - date(1970, 1, 1)).days * 86_400 * 10**9 + 7 * 3600 * 10**9 + 1800 * 10**9
    arr = DayArrays(
        day=day,
        t_ns=t0 + np.arange(n, dtype=np.int64) * 2 * 10**9,
        mid=mid,
        raw_step=raw_step,
        norm_step=tf.transform_target(raw_step, dequantise=False, dtype=np.float32),
        norm_ctx=tf.transform_context(raw_ctx, dtype=np.float32),
        raw_ctx=raw_ctx,
        pre_dm=np.zeros(300, dtype=np.float64),
    )
    return arr, tf


def test_load_ema_checkpoint_roundtrip(tmp_path: Path):
    _, tf = _synth_day(date(2025, 1, 2), n=120, seed=1)
    tf.save(tmp_path / "transform.json")

    tcfg = TrainConfig(split="A", res="2s", seed=7, config_name="sample6m_2s_markov", model=ModelConfig(use_history=True))
    model = LOBGAN(tcfg.model, dm_mean=tf.dm_mean, dm_std=tf.dm_std)
    ema = GeneratorEMA(model, decay=0.999)
    ckpt = {
        "step": 6000,
        "best_step": 6000,
        "best_score": 0.38,
        "config": tcfg.to_dict(),
        "model": model.state_dict(),
        "ema": ema.state_dict(),
    }
    torch.save(ckpt, tmp_path / "best.pt")

    loaded_ema, loaded_tf, meta, dev = load_ema_checkpoint(tmp_path, checkpoint_name="best.pt", device="cpu")
    assert dev == torch.device("cpu")
    assert meta["step"] == 6000
    assert meta["config_name"] == "sample6m_2s_markov"
    assert meta["split"] == "A"
    assert meta["res"] == "2s"
    assert loaded_tf.dm_std == pytest.approx(tf.dm_std)
    for p1, p2 in zip(ema.generator.parameters(), loaded_ema.generator.parameters(), strict=True):
        torch.testing.assert_close(p1, p2)


def test_evaluate_period_long_horizon_and_markdown():
    train_day, tf = _synth_day(date(2025, 1, 10), n=360, seed=2)
    test_day, _ = _synth_day(date(2025, 6, 10), n=360, seed=3)
    w = 32
    bins = fit_train_quantile_bins([train_day.raw_step], block_steps=w)
    train_med_depth = float(np.median(train_day.raw_step[:, TARGET_VOL].sum(axis=1)))

    mdl = PersistenceBaseline(tf)
    horizons = (("64s", 64), ("5min", 300))

    period_res, starts, roll = evaluate_period(
        "test",
        [test_day],
        mdl.sample_step,
        tf,
        res="2s",
        train_bins=bins,
        train_days=[train_day],
        train_median_depth=train_med_depth,
        n_pairs=60,
        n_starts=12,
        n_paths=2,
        n_forecast_starts=10,
        n_forecast_paths=8,
        n_boot=10,
        long_horizons=horizons,
        n_long_starts=8,
        n_long_paths=2,
        seed=42,
    )
    assert period_res["period"] == "test"
    assert set(period_res["long_horizon"]) == {"64s", "5min"}
    assert period_res["long_horizon"]["5min"]["drift"]["depth_ratio_gen_end_over_start"] == pytest.approx(1.0, abs=5e-3)
    assert period_res["long_horizon"]["5min"]["blowup_collapse"]["n_any_blowup"] == 0
    assert period_res["stylized_facts"]["source_horizon"] == "5min"
    assert "2s" in period_res["stylized_facts"]["return_tails"]
    assert "300s" in period_res["stylized_facts"]["return_tails"]
    assert "rv_64s" in period_res["extrapolation"]
    assert "price_realism_ks" in period_res["blocks_64s"]["bootstrap_ci95"]

    # Microstructure + path shape helper directly
    ms = evaluate_microstructure_and_path_shape(starts.real_future, roll.paths)
    assert ms["max_drawdown"]["gen_mean"] == pytest.approx(0.0)
    assert ms["run_lengths"]["gen"]["mean_up_run"] == pytest.approx(0.0)

    # Markdown report builds cleanly with and without baselines
    fake_eval = {
        "meta": {
            "run_dir": "/tmp/run_test",
            "checkpoint": "best.pt",
            "step": 6000,
            "split": "A",
            "res": "2s",
            "seed": 42,
            "parameter_counts": {"history_gru": 67200, "generator": 1339949, "critic": 924161, "total": 2331310},
        },
        "val_checkpoint": {
            "score": 0.388,
            "mean_one_step_ks": 0.11,
            "one_step_ks": {"dm": 0.007, "spread": 0.019},
            "p_zero_real": 0.876,
            "p_zero_gen": 0.869,
            "p_zero_gap": 0.007,
            "ks_64s_return": 0.18,
            "ks_64s_spread": 0.09,
        },
        "val_book_validity": {
            "one_step_projection_rate": 0.02,
            "one_step_invalid_rate": 0.46,
            "rollout_projection_rate": 0.024,
            "rollout_invalid_rate": 0.50,
        },
        "test": period_res,
        "stress": period_res,
        "cost": {"ms_per_64s_block": 1.5, "est_s_per_full_session_batched": 0.63},
    }
    md = build_comparison_markdown(fake_eval, baselines=None)
    assert "## 1. Baselines vs LOB GAN" in md
    assert "## 2. Baselines vs LOB GAN" in md
    assert "## 3. Long-Horizon Stability" in md
    assert "## 4. April Stress Test" in md
    assert "95% bootstrap CIs" in md


def test_extrapolation_and_stylized_facts_edge_cases():
    train_day, tf = _synth_day(date(2025, 1, 10), n=200, seed=10)
    # Create an extreme stress block with high spread and large dm
    stress_blocks = train_day.raw_step[:64].reshape(2, 32, TARGET_DIM).copy()
    stress_blocks[:, :, TARGET_DM] = 5.0
    stress_blocks[:, :, 1] = 4.0

    ex = compute_extrapolation_stats([train_day], stress_blocks, block_steps=32)
    assert ex["rv_64s"]["share_above_train_p99"] == pytest.approx(1.0)
    assert ex["spread"]["share_above_train_p99"] == pytest.approx(1.0)

    # Stylized facts handles non-divisible horizon lengths cleanly
    sf = evaluate_stylized_facts(
        train_day.raw_step[:91][None, :, :],
        train_day.raw_step[:91][None, None, :, :],
        step_s=2.0,
        start_t_ns=np.array([train_day.t_ns[0]]),
    )
    assert sf["return_tails"]["2s"]["ks"] == pytest.approx(0.0)
    assert sf["return_tails"]["60s"]["ks"] == pytest.approx(0.0)
    assert sf["signature_plot"]["2s"]["ratio_gen_over_real"] == pytest.approx(1.0)
    assert sf["depth_profile"]["level1_queue_ks"] == pytest.approx(0.0)
    assert len(sf["intraday_seasonality"]) >= 1

    # Bootstrap CI helper returns ordered intervals
    ci = compute_block_bootstrap_cis(
        stress_blocks, stress_blocks[:, None, :, :], train_bins=None, n_boot=15, seed=0
    )
    assert ci["ret_64s_ks"]["ci95_lo"] <= ci["ret_64s_ks"]["point"] <= ci["ret_64s_ks"]["ci95_hi"]


def test_comparison_markdown_bolds_best_values():
    def _row(val_score, dm_ks, p0_gen, dv_adj, price_ks, crps_2, cov_2):
        return {
            "val_checkpoint": {"score": val_score, "one_step_ks": {"dm": dm_ks, "spread": 0.01}},
            "val_book_validity": {
                "one_step_projection_rate": 0.01,
                "one_step_invalid_rate": 0.02,
                "rollout_projection_rate": 0.01,
                "rollout_invalid_rate": 0.02,
            },
            "test_one_step": {
                "marginals": {
                    "dm": {"ks": dm_ks},
                    "spread": {"ks": 0.01},
                    "dv_ask_1": {"ks": 0.1},
                },
                "zero_move": {"p_zero_real": 0.880, "p_zero_gen": p0_gen},
                "dv_corr": {"adjacent_mean_real": -0.300, "adjacent_mean_gen": dv_adj},
            },
            "test_64s_blocks": {
                "realism_table": {
                    "price_realism": {"ks": price_ks, "w1": 0.1, "kl": 0.1, "js": 0.01},
                    "volume_realism": {"ks": 0.1, "w1": 10.0, "kl": 0.1, "js": 0.01},
                },
                "returns": {"ret_32": {"ks": 0.1}},
                "abs_ret_acf": {"mae": 0.03},
            },
            "test_forecast": {
                "2s": {"crps": crps_2, "coverage_80": cov_2},
                "10s": {"crps": 0.35, "coverage_80": 0.90},
                "60s": {"crps": 0.70, "coverage_80": 0.90},
            },
            "test_book_validity": {
                "one_step_projection_rate": 0.01,
                "one_step_invalid_rate": 0.02,
                "rollout_projection_rate": 0.01,
                "rollout_invalid_rate": 0.02,
            },
        }

    knn = _row(0.12, 0.010, 0.890, +0.200, 0.025, 0.096, 0.920)
    gan_test = _row(0.40, 0.005, 0.878, -0.290, 0.099, 0.096, 0.820)
    eval_res = {
        "meta": {
            "run_dir": "/tmp/run_x",
            "checkpoint": "best.pt",
            "step": 6000,
            "split": "A",
            "res": "2s",
            "seed": 42,
            "parameter_counts": {"history_gru": 1, "generator": 2, "critic": 3, "total": 6},
        },
        "val_checkpoint": gan_test["val_checkpoint"],
        "val_book_validity": gan_test["val_book_validity"],
        "test": {
            "one_step": gan_test["test_one_step"],
            "blocks_64s": gan_test["test_64s_blocks"],
            "forecast": gan_test["test_forecast"],
            "book_validity": {
                "one_step_projection_rate": 0.02,
                "one_step_invalid_rate": 0.40,
                "rollout_64s_projection_rate": 0.02,
                "rollout_64s_invalid_rate": 0.40,
            },
            "long_horizon": {},
        },
        "stress": None,
        "cost": {"ms_per_64s_block": 1.0, "est_s_per_full_session_batched": 0.4},
    }
    md = build_comparison_markdown(eval_res, baselines={"models": {"knn": knn}})
    # k-NN wins Val Score (0.1200) and Price KS (0.0250)
    assert "| **0.1200** |" in md
    assert "| **0.0250** |" in md
    # GAN wins dm KS (0.0050), closest P(dm=0) (0.878 vs 0.880), closest dv adj corr (-0.290 vs -0.300), closest Cov80 (0.820 vs 0.800)
    assert "| **0.0050** |" in md
    assert "| **0.878** (0.880) |" in md
    assert "| **-0.290** (-0.300) |" in md
    assert "| **0.820** /" in md
    # Tied CRPS 2s (0.096) bolded on both rows
    assert md.count("| **0.096** /") == 2

