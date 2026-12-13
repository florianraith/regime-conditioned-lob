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

- `task2/roc_curves.png` — Group I: ROC curves for 2s GAN seeds and k-NN (June and April)
- `task2/feature_importance.png` — Group I: top-5 held-out permutation feature importances (2s GAN)
- `task2/giveaway_distributions.png` — Group I: real vs GAN histograms of the top-5 giveaway features (2s)
- `task2/score_histogram.png` — Group I: out-of-fold P(fake) distributions for real vs fake blocks (2s)
- `task2/auc_by_step_size.png` — Group I: real-vs-fake ROC-AUC across 0.5 s, 1 s, and 2 s (GAN vs k-NN)

## Group J: Market-Impact Experiment (Task 3)

- `task3/impact_curves_by_size.png` — Group J: Impact curves over 0-60 s by order size, simulated vs real (June and April)
- `task3/impact_vs_size_loglog.png` — Group J: Log-log impact against size q with square-root reference and extrapolation region
- `task3/impact_exponent_by_horizon.png` — Group J: Fitted concavity exponent delta with 95% CIs across 0-60 s, real vs simulated
- `task3/temp_vs_perm_impact.png` — Group J: Temporary (0 s) vs permanent (60 s) impact and decay ratio I_60/I_0
- `task3/buy_sell_symmetry.png` — Group J: Buy vs sell market-impact symmetry at h=0 s and h=60 s
- `task3/impact_by_depth_tercile.png` — Group J: Impact by opposite-side L1-5 depth tercile (shallow, medium, deep), real vs simulated
- `task3/aggressive_vs_passive.png` — Group J: Aggressive (q >= L1 queue) vs passive (q < 25% L1 queue) impact, real vs simulated
- `task3/impact_by_regime.png` — Group J: Simulated market impact across start-book RV300 and VSTOXX tercile regimes
- `task3/book_response_heatmap.png` — Group J: Book-response heatmap (levels L1-L10 opposite & same side vs time 0-60 s)
- `task3/spread_response.png` — Group J: Mean spread response (with-order minus baseline) over 0-60 s by order size
- `task3/impact_distribution.png` — Group J: Distribution of 60 s market impact across start books for representative order sizes
- `task3/real_vs_sim_scatter.png` — Group J: Real vs simulated 60 s impact scatter by size bucket (validated vs extrapolation)
- `task3/execution_cost_per_lot.png` — Group J: Mechanical VWAP execution cost and impact per lot vs order size
- `task3/crisis_vs_calm.png` — Group J: Crisis (April stress) vs calm (June test) impact curves and ratio
- `task3/seed_robustness.png` — Group J: Seed robustness of 60 s market-impact curves across 3 training seeds
- `task3/book_only_vs_full.png` — Group J: Full vs book-only injection curves and flow-conditioning contribution
- `task3/event_support_bars.png` — Group J: Real event counts per size bucket with 200-event validation line (extrapolation hatched)
- `task3/out_of_range_map.png` — Group J: Out-of-range training percentiles of injected spread, L1 volume, and flow vs q
- `task3/impact_by_tod.png` — Group J: Market impact grouped by Frankfurt wall-clock window (Open, Midday, US-open)
- `task3/crn_path_pairs.png` — Group J: With-order vs baseline CRN path pairs (20 matched noise draws + bold mean gap)
