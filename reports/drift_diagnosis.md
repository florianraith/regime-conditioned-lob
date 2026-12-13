# 1-Hour Volatility Drift Diagnosis (Group E)

Automated diagnostics from 800 x 1 h rollouts across 3 seeds of `sample6m_2s_markov_cn0p05_flowfix` (Split A).

| Period | Real Var Slope | GAN Var Slope | Frozen-RV Slope | 1h Std Ratio (GAN) | 1h Std Ratio (Frozen RV) | rv_300 End Median Ratio | 1h Invalid Book % | Top Projected Variable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| June Test | 0.87 | 1.24 | 1.20 | 3.29x | 3.54x | 1.03x | 31.3% | `dm` (3.72%) |
| April Stress | 1.00 | 1.31 | 1.36 | 2.79x | 3.74x | 0.95x | 50.0% | `dm` (14.03%) |

- **Primary drift mechanism (June)**: super-diffusive autocorrelation / compounding drift rather than solely `rv_300` feedback (freezing RV changes 1 h std ratio from 3.29x to 3.54x).
- **Condition-noise sweep**: `cn=0` (flowfix s42: 3.31x; pre-flowfix mean: 4.24x) -> `cn=0.05` (flowfix mean: 2.21x; pre-flowfix mean: 1.55x). Configs for `cn=0.02` and `cn=0.1` are ready in `configs/` to complete the sweep on GPU.
- **Projection culprits (June)**: `dm` (3.72%), `ask_gap_7` (2.83%), `ask_gap_3` (2.79%), `bid_gap_10` (2.74%), `bid_gap_8` (2.69%).
