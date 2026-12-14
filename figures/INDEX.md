# Figures Index

## Realism Checks (Signature, Book Shape, Intraday, VSTOXX)

- `realism/main_2s_s42_s43_s44_signature_plot.png` — Main GAN (2s, 3 seeds): signature plot (realised variance/s vs interval and gen/real ratio)
- `realism/main_2s_s42_s43_s44_book_shape.png` — Main GAN (2s, 3 seeds): average book shape (L1-10 bid/ask volume and L1 queue KS)
- `realism/main_2s_s42_s43_s44_intraday_seasonality.png` — Main GAN (2s, 3 seeds): intraday seasonality across 4 UTC buckets (volatility, spread, depth)
- `realism/main_2s_s42_s43_s44_vstoxx_link.png` — Main GAN (2s, 3 seeds): VSTOXX Spearman correlations with 64 s RV and spread
- `realism/main_1s_s42_signature_plot.png` — Main GAN (1s, 1 seed): signature plot (realised variance/s vs interval and gen/real ratio)
- `realism/main_1s_s42_book_shape.png` — Main GAN (1s, 1 seed): average book shape (L1-10 bid/ask volume and L1 queue KS)
- `realism/main_1s_s42_intraday_seasonality.png` — Main GAN (1s, 1 seed): intraday seasonality across 4 UTC buckets (volatility, spread, depth)
- `realism/main_1s_s42_vstoxx_link.png` — Main GAN (1s, 1 seed): VSTOXX Spearman correlations with 64 s RV and spread
- `realism/main_0p5s_s42_signature_plot.png` — Main GAN (0p5s, 1 seed): signature plot (realised variance/s vs interval and gen/real ratio)
- `realism/main_0p5s_s42_book_shape.png` — Main GAN (0p5s, 1 seed): average book shape (L1-10 bid/ask volume and L1 queue KS)
- `realism/main_0p5s_s42_intraday_seasonality.png` — Main GAN (0p5s, 1 seed): intraday seasonality across 4 UTC buckets (volatility, spread, depth)
- `realism/main_0p5s_s42_vstoxx_link.png` — Main GAN (0p5s, 1 seed): VSTOXX Spearman correlations with 64 s RV and spread
## Group I: Real-vs-Fake Classifier Test (Task 2)

- `i_task2/i01_roc_curves.png` — Group I: ROC curves for 2s GAN seeds and k-NN (June and April)
- `i_task2/i02_feature_importance.png` — Group I: top-5 held-out permutation feature importances (2s GAN)
- `i_task2/i03_giveaway_distributions.png` — Group I: real vs GAN histograms of the top-5 giveaway features (2s)
- `i_task2/i04_score_histogram.png` — Group I: out-of-fold P(fake) distributions for real vs fake blocks (2s)
- `i_task2/i05_auc_by_step_size.png` — Group I: real-vs-fake ROC-AUC across 0.5 s, 1 s, and 2 s (GAN vs k-NN)

## Group J: Market-Impact Experiment (Task 3)

- `j_task3/j01_impact_curves_by_size.png` — Group J: Impact curves over 0-60 s by order size, simulated vs real (June and April)
- `j_task3/j02_impact_vs_size_loglog.png` — Group J: Log-log impact against size q with square-root reference and extrapolation region
- `j_task3/j03_impact_exponent_by_horizon.png` — Group J: Fitted concavity exponent delta with 95% CIs across 0-60 s, real vs simulated
- `j_task3/j04_temp_vs_perm_impact.png` — Group J: Temporary (0 s) vs permanent (60 s) impact and decay ratio I_60/I_0
- `j_task3/j05_buy_sell_symmetry.png` — Group J: Buy vs sell market-impact symmetry at h=0 s and h=60 s
- `j_task3/j06_impact_by_depth_tercile.png` — Group J: Impact by opposite-side L1-5 depth tercile (shallow, medium, deep), real vs simulated
- `j_task3/j07_aggressive_vs_passive.png` — Group J: Aggressive (q >= L1 queue) vs passive (q < 25% L1 queue) impact, real vs simulated
- `j_task3/j08_impact_by_regime.png` — Group J: Simulated market impact across start-book RV300 and VSTOXX tercile regimes
- `j_task3/j09_book_response_heatmap.png` — Group J: Book-response heatmap (levels L1-L10 opposite & same side vs time 0-60 s)
- `j_task3/j10_spread_response.png` — Group J: Mean spread response (with-order minus baseline) over 0-60 s by order size
- `j_task3/j11_impact_distribution.png` — Group J: Distribution of 60 s market impact across start books for representative order sizes
- `j_task3/j12_real_vs_sim_scatter.png` — Group J: Real vs simulated 60 s impact scatter by size bucket (validated vs extrapolation)
- `j_task3/j13_execution_cost_per_lot.png` — Group J: Mechanical VWAP execution cost and impact per lot vs order size
- `j_task3/j14_crisis_vs_calm.png` — Group J: Crisis (April stress) vs calm (June test) impact curves and ratio
- `j_task3/j15_seed_robustness.png` — Group J: Seed robustness of 60 s market-impact curves across 3 training seeds
- `j_task3/j16_book_only_vs_full.png` — Group J: Full vs book-only injection curves and flow-conditioning contribution
- `j_task3/j17_event_support_bars.png` — Group J: Real event counts per size bucket with 200-event validation line (extrapolation hatched)
- `j_task3/j18_out_of_range_map.png` — Group J: Out-of-range training percentiles of injected spread, L1 volume, and flow vs q
- `j_task3/j19_impact_by_tod.png` — Group J: Market impact grouped by Frankfurt wall-clock window (Open, Midday, US-open)
- `j_task3/j20_crn_path_pairs.png` — Group J: With-order vs baseline CRN path pairs (20 matched noise draws + bold mean gap)

## Group C: Report-Number Summaries

- `c_report/c01_benchmark_bars.png` — Group C: Benchmark bars comparing main LOB GAN vs Persistence, VAR(1), and k-NN across 2 s, 1 s, 0.5 s
- `c_report/c02_design_ladder.png` — Group C: Design ladder (GRU -> Markov -> +cond. noise -> +flowfix) with seed mean and min-max range
- `c_report/c03_volatility_drift_curve.png` — Group C: Volatility drift curve (Gen/Real std ratio at 64 s, 5 min, 30 min, 1 h across all runs)
- `c_report/c04_seed_scatter.png` — Group C: Scatter of validation checkpoint score against 1 h std ratio across all evaluated runs
- `c_report/c05_early_checkpoint_scatter.png` — Group C: Selected checkpoint step vs 64 s rollout invalid-book share across all runs
- `c_report/c06_walk_forward_bars.png` — Group C: Walk-forward Split B0-B3 bars comparing GAN vs k-NN per test month
- `c_report/c07_stress_dumbbell.png` — Group C: Stress dumbbell chart comparing June test vs April stress metrics (main 2 s GAN)
- `c_report/c08_coverage_plot.png` — Group C: 80% forecast coverage at 2 s, 10 s, and 60 s for main GAN vs baselines (dashed line at 0.80)
- `c_report/c09_scorecard_heatmap.png` — Group C: Scorecard heatmap of all evaluated runs x key metrics coloured by quality bands
- `c_report/c10_resolution_comparison.png` — Group C: Main-model comparison across 0.5 s, 1 s, and 2 s resolutions (Split A)
## Group D: Real Data Only

- `d_real/d01_real_signature_plot.png` — Group D: Real FESX signature plot with day-to-day IQR and min-max bands (June & April)
- `d_real/d02_real_abs_return_acf.png` — Group D: Real FESX |r| autocorrelation from 2 s to 10 min (June vs April)
- `d_real/d03_real_depth_profile.png` — Group D: Real FESX mirrored depth profile across levels 1-10 (June & April)
- `d_real/d04_real_intraday_seasonality.png` — Group D: Real FESX intraday seasonality of volatility, spread, and depth (June vs April)
- `d_real/d05_real_vstoxx_relationship.png` — Group D: Real FESX 64 s realised volatility against VSTOXX level (June & April)
- `d_real/d06_real_spread_shares.png` — Group D: Real FESX spread-state shares (1, 2, 3+ ticks; June vs April)
- `d_real/d07_real_order_flow.png` — Group D: Real FESX book-imbalance ACF and binned OFI_1 vs next mid move (June vs April)
- `d_real/d08_real_empirical_impact.png` — Group D: Real empirical price move after trades by signed-volume bucket and horizon (June & April)
## Group A: Generated vs Real

- `a_gen-vs-real/a01_fan_chart_paths.png` — Group A: Fan chart of 100 simulated paths (64 s & 1 h) from calm June, busy June, and April crisis starts
- `a_gen-vs-real/a02_order_book_heatmap.png` — Group A: Order-book levels x time volume heatmap (real vs GAN minute, June & April)
- `a_gen-vs-real/a03_next_step_histograms.png` — Group A: Next-step histograms of dm, spread, and trade count with KS distances (June & April)
- `a_gen-vs-real/a04_return_64s_distribution.png` — Group A: 64 s return histogram and 0.1-99.9% tail QQ plot, Real vs GAN vs k-NN (June & April)
- `a_gen-vs-real/a05_level_volume_histograms_june.png` — Group A: 2x10 level-volume histograms (Ask/Bid L1-L10), Real vs GAN (June Test)
- `a_gen-vs-real/a05_level_volume_histograms_april.png` — Group A: 2x10 level-volume histograms (Ask/Bid L1-L10), Real vs GAN (April Stress)
- `a_gen-vs-real/a06_volume_change_corr_heatmaps.png` — Group A: 20x20 volume-change correlation heatmaps (Real, GAN, Difference; June & April)
- `a_gen-vs-real/a07_abs_return_acf.png` — Group A: |r| autocorrelation from 2 s to 10 min, Real vs GAN (3 seeds, June & April)
- `a_gen-vs-real/a08_signature_plot.png` — Group A: Volatility signature plot (RV/s vs interval) with Gen/Real ratio sub-panel (June & April)
- `a_gen-vs-real/a09_depth_profile.png` — Group A: Mirrored depth profile (bid left, ask right, levels 1-10), Real vs GAN (June & April)
- `a_gen-vs-real/a10_intraday_seasonality.png` — Group A: Intraday seasonality of volatility, spread, and depth (30-min + 4-bucket, June & April)
- `a_gen-vs-real/a11_vstoxx_relationship.png` — Group A: 64 s realised volatility against VSTOXX level with Spearman correlations (June & April)
- `a_gen-vs-real/a12_spread_state_shares.png` — Group A: Spread-state shares (1, 2, 3+ ticks) for Real, GAN 1-step/64 s, and k-NN (June & April)
- `a_gen-vs-real/a13_order_flow_plots.png` — Group A: Order-flow imbalance ACF, OFI-return correlation, and binned OFI vs next dm (June & April)
- `a_gen-vs-real/a14_pit_histogram.png` — Group A: 20-bin PIT calibration histograms for dm, dv_ask_1, and dv_bid_1 (June & April)
- `a_gen-vs-real/a15_spread_depth_over_1h.png` — Group A: Spread and total depth median/10-90% bands across 1 h rollouts, Real vs GAN (June & April)

## Group B: Direction (Price & Trade)

- `b_direction/b01_confusion_matrix.png` — Group B1: 64 s price-direction confusion matrices (counts & row shares), GAN vs k-NN (June & April)
- `b_direction/b02_accuracy_vs_horizon.png` — Group B1: Price-direction hit rate at 2-64 s for GAN, k-NN, always-flat, and 1/3 coin flip (June & April)
- `b_direction/b03_direction_reliability.png` — Group B1: Direction reliability curves (10 bins for P(up), P(down), P(flat) at 10 s & 64 s, June & April)
- `b_direction/b04_direction_scores.png` — Group B1: Brier score and log loss for GAN, k-NN, and training base-rate forecasts (10-64 s, June & April)

## Group E: Drift Diagnosis

- `e_drift/e01_variance_growth_curve.png` — Group E: Log-log variance growth curve Var(mid(t+h)-mid(t)) with power-law slopes and frozen-RV feedback test
- `e_drift/e02_per_step_volatility.png` — Group E: One-step dm volatility at steps 1, 100, 500, 1800 and 1-min trajectory (Real vs GAN vs frozen RV)
- `e_drift/e03_context_feedback_trace.png` — Group E: Recomputed context rv_300 median and 10-90% band over 1 h rollouts vs real range
- `e_drift/e04_condition_noise_sweep.png` — Group E: Condition-noise sweep (1 h std ratio vs noise level 0, 0.02, 0.05, 0.1)
- `e_drift/e05_projection_by_variable.png` — Group E: Per-variable projection/clamping rate across all 45 target columns (June & April)

## Group F: Failure Analysis

- `f_failure/f01_error_timeline.png` — Group F: 121-day error timeline (daily 64 s Price KS & 60 s Cov80) shaded by split with VSTOXX overlay
- `f_failure/f02_error_by_stress_decile.png` — Group F: 64 s Price KS, 60 s CRPS, and 60 s Cov80 binned by VSTOXX and rv_300 deciles (GAN vs k-NN)
- `f_failure/f03_extrapolation_map.png` — Group F: Extrapolation map showing June and April spread, depth, and 64 s RV percentiles in training ECDF
- `f_failure/f04_reliability_diagram.png` — Group F: Central-interval reliability diagram (10%-90% nominal vs actual coverage at 2, 10, 60 s)
- `f_failure/f05_crps_vs_horizon.png` — Group F: CRPS and 80% coverage across horizons 2, 4, 10, 20, 30, 60 s for GAN, k-NN, VAR(1), Persistence

## Group G: Price Formation

- `g_price-formation/g01_move_prob_vs_imbalance.png` — Group G: P(dm > 0 | dm != 0) against level-1 queue imbalance, Real vs GAN vs k-NN (June & April)
- `g_price-formation/g02_implicit_impact_curve.png` — Group G: Implicit impact curves by own signed_vol bucket in ordinary 64 s rollouts (Real vs GAN, June & April)
- `g_price-formation/g03_move_size_vs_queue_and_spread.png` — Group G: P(dm != 0) and mean |dm| by L1 queue tercile and spread state (Real vs GAN vs k-NN, June & April)
- `g_price-formation/g04_conditional_spread.png` — Group G: Conditional std of per-level volume changes (GAN 64 draws vs k-NN 50 neighbours, June & April)
