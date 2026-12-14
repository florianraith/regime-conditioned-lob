"""Unit and integration tests for Task 3 (market-impact injection, empirical, simulated, report)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS, sample_window_ns
from lobgen.common.flows import flow_vector
from lobgen.common.transforms import (
    GANTransform,
    L,
    STATE_ASK_GAPS,
    STATE_ASK_VOL,
    STATE_BID_GAPS,
    STATE_BID_VOL,
    STATE_SPREAD,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_STATE,
    rebuild_book_prices,
)
from lobgen.lobgan.impact_empirical import (
    day_bootstrap_means,
    extract_day_empirical_events,
    fit_loglog_concavity,
)
from lobgen.lobgan.impact_report import (
    discover_impact_artifacts,
    evaluate_impact_tests,
    run_impact_report,
)
from lobgen.lobgan.impact_simulated import (
    _finalize_summary_aggregates,
    compute_simulated_concavity,
    start_bootstrap_means,
)
from lobgen.lobgan.inject import (
    IMPACT_HORIZONS_S,
    TrainBookReference,
    inject_order_single,
    inject_starts,
)
from lobgen.lobgan.model import GeneratorEMA, LOBGAN, ModelConfig, make_gan_step_sampler
from lobgen.lobgan.simulate import RolloutStarts, run_rollouts


def _handmade_step(
    *,
    spread: int = 1,
    ask_gaps: list[int] | None = None,
    bid_gaps: list[int] | None = None,
    ask_vols: list[int] | None = None,
    bid_vols: list[int] | None = None,
    dm: float = 0.0,
    n_upd: int = 5,
    n_trd: int = 1,
    signed_vol: int = 2,
    ofi_1: int = 3,
    ofi_10: int = 10,
) -> np.ndarray:
    ag = np.array(ask_gaps if ask_gaps is not None else [1] * (L - 1), dtype=np.float64)
    bg = np.array(bid_gaps if bid_gaps is not None else [1] * (L - 1), dtype=np.float64)
    av = np.array(ask_vols if ask_vols is not None else [10 * (k + 1) for k in range(L)], dtype=np.float64)
    bv = np.array(bid_vols if bid_vols is not None else [10 * (k + 1) for k in range(L)], dtype=np.float64)
    state = np.concatenate([[float(spread)], ag, bg, av, bv])
    flow = flow_vector([n_upd], [n_trd], [signed_vol], [ofi_1], [ofi_10])[0].astype(np.float64)
    return np.concatenate([[dm], state, flow])


def test_inject_buy_exact_l1_lifts_ask_by_gap_and_mid_by_half() -> None:
    # bid_1 = 100, ask_1 = 101 (mid = 100.5, spread = 1), ask_2 = 103 (gap = 2 ticks).
    raw = _handmade_step(
        spread=1,
        ask_gaps=[2, 1, 1, 1, 1, 1, 1, 1, 1],
        ask_vols=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    )
    res = inject_order_single(100.5, raw, side=1, q=10, fill_l10_vol=77.0, book_only=False)

    assert res.q_filled == 10
    assert not res.capped
    assert res.levels_hit == 1
    assert res.levels_cleared == 1
    assert res.vol_taken_l1 == 10
    assert res.new_mid == pytest.approx(101.5)
    assert res.delta_mid == pytest.approx(1.0)
    assert res.impact_0 == pytest.approx(1.0)
    assert res.vwap_exec_price == pytest.approx(101.0)
    assert res.exec_cost_ticks == pytest.approx(0.5)

    new_ask_px, new_bid_px = rebuild_book_prices(res.new_mid, res.raw_step_new[TARGET_STATE])
    assert new_ask_px[0] == 103
    assert new_bid_px[0] == 100
    assert new_ask_px[-1] == 112  # old ask_10 was 101 + 2 + 8*1 = 111, new L10 is 112
    assert res.raw_step_new[TARGET_SPREAD] == pytest.approx(3.0)
    assert res.raw_step_new[TARGET_ASK_VOL][0] == pytest.approx(20.0)
    assert res.raw_step_new[TARGET_ASK_VOL][-1] == pytest.approx(77.0)
    assert res.raw_step_new[TARGET_DM] == pytest.approx(1.0)

    # Flow updated in raw units: signed_vol 2 + 10 = 12, ofi_1 3 + 10 = 13, ofi_10 10 + 10 = 20.
    f_new = res.raw_step_new[TARGET_FLOW]
    assert np.expm1(f_new[0]) == pytest.approx(6.0)
    assert np.expm1(f_new[1]) == pytest.approx(2.0)
    assert np.sinh(f_new[2]) == pytest.approx(12.0)
    assert np.sinh(f_new[3]) == pytest.approx(13.0)
    assert np.sinh(f_new[4]) == pytest.approx(20.0)


def test_inject_sell_exact_l1_mirror_and_negative_flow() -> None:
    # bid_1 = 100, bid_2 = 97 (gap = 3 ticks), ask_1 = 101, mid = 100.5.
    raw = _handmade_step(
        spread=1,
        bid_gaps=[3, 1, 1, 1, 1, 1, 1, 1, 1],
        bid_vols=[15, 25, 35, 45, 55, 65, 75, 85, 95, 105],
        signed_vol=0,
        ofi_1=0,
        ofi_10=0,
    )
    res = inject_order_single(100.5, raw, side=-1, q=15, fill_l10_vol=88.0, book_only=False)

    assert res.q_filled == 15
    assert res.new_mid == pytest.approx(99.0)
    assert res.delta_mid == pytest.approx(-1.5)
    assert res.impact_0 == pytest.approx(1.5)
    new_ask_px, new_bid_px = rebuild_book_prices(res.new_mid, res.raw_step_new[TARGET_STATE])
    assert new_bid_px[0] == 97
    assert new_ask_px[0] == 101
    assert new_bid_px[-1] == 88  # old bid_10 was 100 - 3 - 8*1 = 89, new L10 is 88
    assert res.raw_step_new[TARGET_BID_VOL][-1] == pytest.approx(88.0)

    f_new = res.raw_step_new[TARGET_FLOW]
    assert np.sinh(f_new[2]) == pytest.approx(-15.0)
    assert np.sinh(f_new[3]) == pytest.approx(-15.0)
    assert np.sinh(f_new[4]) == pytest.approx(-15.0)


def test_inject_partial_multilevel_cap_and_book_only() -> None:
    raw = _handmade_step(spread=1, ask_vols=[10, 20, 30, 10, 10, 10, 10, 10, 10, 10])

    # Partial fill on L1: zero immediate price impact.
    p_res = inject_order_single(100.5, raw, side=1, q=4, fill_l10_vol=50.0)
    assert p_res.impact_0 == pytest.approx(0.0)
    assert p_res.levels_hit == 1
    assert p_res.levels_cleared == 0
    assert p_res.raw_step_new[TARGET_ASK_VOL][0] == pytest.approx(6.0)

    # Multi-level walk: 10 (at 101) + 20 (at 102) + 5 (at 103) = 35 lots.
    m_res = inject_order_single(100.5, raw, side=1, q=35, fill_l10_vol=50.0)
    assert m_res.q_filled == 35
    assert not m_res.capped
    assert m_res.levels_hit == 3
    assert m_res.levels_cleared == 2
    assert m_res.vol_taken_l1 == 10
    assert m_res.vwap_exec_price == pytest.approx((10 * 101 + 20 * 102 + 5 * 103) / 35.0)
    assert m_res.raw_step_new[TARGET_ASK_VOL][0] == pytest.approx(25.0)
    assert np.sinh(m_res.raw_step_new[TARGET_FLOW][3]) == pytest.approx(3.0 + 10.0)
    assert np.sinh(m_res.raw_step_new[TARGET_FLOW][4]) == pytest.approx(10.0 + 35.0)

    # Book-only leaves F unchanged while book state S and impact_0 match full injection.
    bo_res = inject_order_single(100.5, raw, side=1, q=35, fill_l10_vol=50.0, book_only=True)
    assert np.allclose(bo_res.raw_step_new[TARGET_STATE], m_res.raw_step_new[TARGET_STATE])
    assert bo_res.impact_0 == pytest.approx(m_res.impact_0)
    assert np.allclose(bo_res.raw_step_new[TARGET_FLOW], raw[TARGET_FLOW])

    # Capped when q exceeds all 10 original levels (total = 130).
    c_res = inject_order_single(100.5, raw, side=1, q=500, fill_l10_vol=50.0)
    assert c_res.capped
    assert c_res.q_filled == 130
    assert c_res.levels_cleared == 10
    new_ap, new_bp = rebuild_book_prices(c_res.new_mid, c_res.raw_step_new[TARGET_STATE])
    assert new_ap[0] == 111  # old ask_10 was 110; all 10 cleared so new ask_1 is 111
    assert np.all(np.diff(new_ap) == 1)
    assert np.all(c_res.raw_step_new[TARGET_ASK_VOL] == 50.0)


def test_crn_twin_rollouts_zero_diff_for_q0_and_nonzero_for_q50() -> None:
    rng = np.random.default_rng(7)
    n_train = 64
    raw_train = np.stack([_handmade_step(ask_vols=[20 + i % 15] * L, bid_vols=[20 + (i * 3) % 15] * L) for i in range(n_train)])
    ctx_train = rng.normal(size=(n_train, 8))
    tf = GANTransform.fit_arrays(
        raw_train[:, TARGET_DM],
        raw_train[:, TARGET_STATE],
        raw_train[:, TARGET_FLOW],
        ctx_train,
    )
    train_ref = TrainBookReference.from_arrays(raw_train)

    mcfg = ModelConfig(use_history=False, gen_hidden=32, cond_hidden=32, gen_blocks=1, critic_hidden=32, critic_blocks=1)
    model = LOBGAN(mcfg, dm_mean=tf.dm_mean, dm_std=tf.dm_std)
    ema = GeneratorEMA(model)
    step_fn = make_gan_step_sampler(ema, tf, "cpu", batch_size=16)

    m = 4
    w = 32
    raw_starts = raw_train[:m].copy()
    norm_starts = tf.transform_target(raw_starts, dequantise=False, dtype=np.float32)
    hist = np.repeat(norm_starts[:, None, :], w, axis=1)
    starts = RolloutStarts(
        day_indices=np.zeros(m, dtype=np.int64),
        start_t=np.arange(w, w + m, dtype=np.int64),
        init_mid=np.full(m, 100.5, dtype=np.float64),
        init_t_ns=np.full(m, sample_window_ns(date(2025, 6, 9))[0] + 600 * NS, dtype=np.int64),
        init_hist_norm=hist,
        init_raw_ctx=np.zeros((m, 8), dtype=np.float64),
        init_trailing_dm=np.zeros((m, 300), dtype=np.float64),
        real_future=np.zeros((m, 5, TARGET_DIM), dtype=np.float64),
        exog_raw_ctx=None,
    )

    base = run_rollouts(starts, step_fn, tf, res="2s", horizon_steps=5, n_paths=4, seed=123, batch_size=16)
    inj0 = inject_starts(starts, side=1, q=0, transform=tf, raw_steps=raw_starts, train_ref=train_ref)
    run0 = run_rollouts(inj0.starts, step_fn, tf, res="2s", horizon_steps=5, n_paths=4, seed=123, batch_size=16)
    assert np.array_equal(base.mids, run0.mids)

    inj50 = inject_starts(starts, side=1, q=50, transform=tf, raw_steps=raw_starts, train_ref=train_ref)
    run50 = run_rollouts(inj50.starts, step_fn, tf, res="2s", horizon_steps=5, n_paths=4, seed=123, batch_size=16)
    assert np.all(inj50.impact_0 > 0)
    assert not np.array_equal(base.mids, run50.mids)
    assert inj50.oor_summary is not None
    assert 0.0 <= inj50.oor_summary["spread_pct_mean"] <= 100.0


def test_empirical_events_and_concavity_math() -> None:
    day = date(2025, 6, 9)
    s0, _ = sample_window_ns(day)
    n = 80
    t_ns = s0 + (np.arange(1, n + 1, dtype=np.int64) * 2 * NS)
    # Construct mid that rises +1 tick at step 10 (buy Q=+10) and stays +1, and drops -2 ticks at step 20 (sell Q=-25).
    bp = np.full(n, 5000, dtype=np.int32)
    ap = np.full(n, 5001, dtype=np.int32)
    bp[10:20] += 1
    ap[10:20] += 1
    bp[20:] -= 1
    ap[20:] -= 1

    sv = np.zeros(n, dtype=np.int32)
    sv[10] = 10
    sv[20] = -25
    sv[n - 5] = 10  # too close to end (needs k + 30 < n), must be dropped!

    data: dict[str, np.ndarray] = {"t_ns": t_ns, "signed_vol": sv}
    for lvl in range(1, L + 1):
        data[f"ask_price_{lvl}"] = ap + (lvl - 1)
        data[f"bid_price_{lvl}"] = bp - (lvl - 1)
        data[f"ask_vol_{lvl}"] = np.full(n, 10, dtype=np.int32)
        data[f"bid_vol_{lvl}"] = np.full(n, 20, dtype=np.int32)
    df = pd.DataFrame(data)

    ev = extract_day_empirical_events(df, day, day_code=0)
    assert len(ev) == 2
    row_buy = ev.iloc[0]
    assert row_buy["side"] == 1
    assert row_buy["bucket"] == "10-24"
    assert row_buy["aggr_group"] == "aggressive"  # 10 / 10 == 1.0
    assert row_buy["impact_0s"] == pytest.approx(1.0)
    assert row_buy["impact_6s"] == pytest.approx(1.0)  # step 13 still +1
    assert row_buy["impact_30s"] == pytest.approx(-1.0)  # step 25 is after the -2 move

    row_sell = ev.iloc[1]
    assert row_sell["side"] == -1
    assert row_sell["bucket"] == "25-49"
    assert row_sell["impact_0s"] == pytest.approx(2.0)  # (-1) * ((4999.5) - (5001.5)) = +2.0
    assert row_sell["impact_60s"] == pytest.approx(2.0)

    # Concavity fit exact power law I = 0.2 * q^0.5.
    qs = np.array([1, 4, 16, 64], dtype=np.float64)
    ys = 0.2 * np.sqrt(qs)
    delta, kappa, r2, n_used = fit_loglog_concavity(qs, ys)
    assert delta == pytest.approx(0.5, abs=1e-12)
    assert kappa == pytest.approx(0.2, abs=1e-12)
    assert r2 == pytest.approx(1.0, abs=1e-12)
    assert n_used == 4

    # Day bootstrap CI sanity
    vals = np.column_stack([np.ones(20), np.linspace(0.0, 2.0, 20)])
    dc = np.repeat(np.arange(4), 5)
    m_b, lo_b, hi_b = day_bootstrap_means(vals, dc, n_days=4, n_boot=200, seed=0)
    assert m_b[0] == pytest.approx(1.0)
    assert lo_b[1] <= m_b[1] <= hi_b[1]


def test_impact_report_end_to_end_on_synthetic_artifacts(tmp_path: Path) -> None:
    impact_dir = tmp_path / "impact"
    impact_dir.mkdir()
    rng = np.random.default_rng(42)

    sizes = (1, 2, 5, 10, 20, 50, 100, 200, 500)
    for period, scale in (("test", 1.0), ("stress", 1.5)):
        # Empirical JSON
        by_bucket = {}
        for lbl, lo, hi in (("1", 1, 1), ("2-4", 2, 4), ("5-9", 5, 9), ("10-24", 10, 24), ("25-49", 25, 49), ("50-99", 50, 99), ("100-249", 100, 249), ("250+", 250, None)):
            mq = float(lo if hi is None else 0.5 * (lo + hi))
            base = scale * 0.12 * (mq ** 0.5)
            n_ev = 500 if lo < 100 else 40
            by_bucket[lbl] = {
                "n_events": n_ev,
                "mean_abs_q": mq,
                "median_abs_q": mq,
                "q_min": lo,
                "q_max": hi,
                "extrapolation": lo >= 100 or n_ev < 200,
                "validated": lo < 100 and n_ev >= 200,
                "decay_60_over_0": 0.8,
                "horizons": {
                    f"{h}s": {"mean": base * (1.0 - 0.003 * h), "ci_low": base * 0.6, "ci_high": base * 1.4}
                    for h in IMPACT_HORIZONS_S
                },
            }
        emp_payload = {
            "period": period,
            "n_events_total": 3000,
            "overall": {"decay_60_over_0": 0.8},
            "by_bucket": by_bucket,
            "by_depth_tercile": {
                t: {"horizons": {f"{h}s": {"mean": scale * v} for h in IMPACT_HORIZONS_S}}
                for t, v in (("shallow", 0.5), ("medium", 0.3), ("deep", 0.15))
            },
            "by_aggressiveness": {
                g: {"horizons": {f"{h}s": {"mean": scale * v} for h in IMPACT_HORIZONS_S}}
                for g, v in (("aggressive", 0.6), ("passive", 0.1))
            },
            "by_tod": {
                k: {"horizons": {f"{h}s": {"mean": scale * 0.25} for h in IMPACT_HORIZONS_S}}
                for k in ("Open (09:00-10:00)", "Midday (11:00-14:00)", "US-open (15:30-16:30)")
            },
            "concavity_validated": {
                "by_horizon": {f"{h}s": {"delta": 0.5, "ci_low": 0.42, "ci_high": 0.58} for h in IMPACT_HORIZONS_S}
            },
        }
        (impact_dir / f"empirical_{period}.json").write_text(json.dumps(emp_payload))

        # Two synthetic seeds (full + book_only)
        for seed in (42, 43):
            run_name = f"sample6m_2s_markov_cn0p05_flowfix_splitA_s{seed}_test"
            for book_only in (False, True):
                bo_factor = 0.7 if book_only else 1.0
                rows = []
                orders = {}
                for q in sizes:
                    for side in (1, -1):
                        side_name = "buy" if side == 1 else "sell"
                        m = 30
                        opp_l1 = rng.integers(5, 80, size=m)
                        opp_l5 = opp_l1 * 5
                        depth_scale = np.where(opp_l5 < np.median(opp_l5), 1.3, 0.7)
                        base_imp = scale * bo_factor * 0.12 * (q ** 0.5) * depth_scale
                        rec = {
                            "start_idx": np.arange(m),
                            "day": np.full(m, "2025-06-09"),
                            "day_code": np.zeros(m, dtype=np.int64),
                            "start_t": np.arange(32, 32 + m),
                            "t_ns": np.arange(m, dtype=np.int64),
                            "local_hour": np.full(m, 11.5, dtype=np.float32),
                            "tod_bucket": np.full(m, "Midday (11:00-14:00)"),
                            "side": np.full(m, side, dtype=np.int8),
                            "q": np.full(m, q, dtype=np.int32),
                            "q_filled": np.full(m, q, dtype=np.int32),
                            "capped": np.full(m, q >= 500),
                            "levels_hit": np.ones(m, dtype=np.int16),
                            "levels_cleared": np.zeros(m, dtype=np.int16),
                            "vol_taken_l1": np.minimum(q, opp_l1).astype(np.int32),
                            "spread_before": np.ones(m, dtype=np.int32),
                            "opp_l1_vol": opp_l1.astype(np.int32),
                            "opp_depth_l5": opp_l5.astype(np.int32),
                            "aggr_ratio": q / opp_l1,
                            "aggr_group": np.where(q >= opp_l1, "aggressive", np.where(q < 0.25 * opp_l1, "passive", "intermediate")),
                            "rv_300": rng.uniform(0.5, 2.0, size=m),
                            "vx_level": rng.uniform(15.0, 25.0, size=m),
                            "exec_cost_ticks": np.full(m, 0.5 + 0.01 * q),
                        }
                        for h in IMPACT_HORIZONS_S:
                            rec[f"impact_{h}s"] = base_imp * (1.0 - 0.002 * h) + rng.normal(0, 0.01, size=m)
                        rows.append(pd.DataFrame(rec))
                        orders[f"{side_name}_{q}"] = {
                            "side": side,
                            "q": q,
                            "spread_response_mean_all_steps": np.linspace(0.5, 0.05, 31).tolist(),
                            "delta_opp_vol_31x10": np.zeros((31, 10)).tolist(),
                            "delta_same_vol_31x10": np.zeros((31, 10)).tolist(),
                            "oor": {
                                "capped_share": 0.05 if q >= 500 else 0.0,
                                "spread_pct_mean": min(99.5, 50.0 + 0.1 * q),
                                "spread_pct_p95": min(100.0, 60.0 + 0.1 * q),
                                "spread_gt_p99_share": 0.2 if q >= 200 else 0.01,
                                "l1_vol_pct_mean": 45.0,
                                "l1_vol_pct_p05": 10.0,
                                "l1_vol_pct_p95": 90.0,
                                "abs_signed_vol_pct_mean": min(100.0, 70.0 + 0.1 * q),
                                "abs_signed_vol_gt_p99_share": 1.0 if q >= 200 else 0.0,
                                "abs_signed_vol_gt_max_share": 0.0,
                            },
                        }
                df = pd.concat(rows, ignore_index=True)
                agg = _finalize_summary_aggregates(df, sizes, n_boot=50, seed=seed)
                suffix = "_bookonly" if book_only else ""
                stem = f"simulated_{run_name}_{period}{suffix}"
                df.to_parquet(impact_dir / f"{stem}.parquet", index=False)
                payload = {
                    "config": {"run_name": run_name, "period": period, "book_only": book_only},
                    "meta": {"seed": seed},
                    "sizes": list(sizes),
                    "orders": orders,
                    "crn_example_pairs": {
                        "rep_start": {"day": "2025-06-09", "init_mid": 5000.5, "base_mids": np.full((10, 30), 5000.5).tolist()},
                        "buy_50": {"init_mid_injected": 5001.5, "with_q_mids": np.full((10, 30), 5001.5).tolist()},
                    },
                    "aggregates": agg,
                }
                (impact_dir / f"{stem}.json").write_text(json.dumps(payload))

    report_dir = tmp_path / "reports"
    fig_dir = tmp_path / "figures" / "j_task3"
    eval_res, js_path, md_path, entries = run_impact_report(
        impact_dir,
        report_dir=report_dir,
        fig_dir=fig_dir,
        eval_json_dir=None,
        update_index=True,
    )
    assert js_path.is_file()
    assert md_path.is_file()
    assert len(entries) == 20
    for rel_png, _ in entries:
        png = tmp_path / "figures" / rel_png
        pdf = png.with_suffix(".pdf")
        assert png.is_file() and png.stat().st_size > 1000
        assert pdf.is_file() and pdf.stat().st_size > 1000

    jt = eval_res["periods"]["test"]["tests"]
    assert jt["test_1_concavity"]["pass"] is True
    assert jt["test_2_aggressive_vs_passive"]["pass"] is True
    assert jt["test_3_depth"]["pass"] is True
    assert jt["test_5_symmetry"]["pass"] is True
    assert jt["test_6_sim_vs_real"]["n_validated_cells"] > 0
    assert jt["test_8_seed_stability"]["pass"] is True
    assert jt["test_9_book_only"]["n_matched_seeds"] == 2
    assert eval_res["test_7_calm_vs_crisis"]["pass"] is True
