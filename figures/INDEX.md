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
