# Extra Realism Checks — Main Models Summary

Checks computed from `reports/json/*_eval_best.json` (Split A main model per step size, grouping all available seeds together). Target rules of thumb: signature ratio in `[0.80, 1.25]`, generated curves inside the real day-to-day range, and VSTOXX Spearman correlations matching sign and scale.

## 1. Signature Plot Ratios (Gen / Real RV per Second)

| Model (seeds) | Period | 2s | 4s | 10s | 30s | 60s | 120s | 300s | Inside [0.80, 1.25] | Inside Real Day Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sample6m_2s_markov_cn0p05_flowfix (2s) (3) | June test | 1.43 ± 0.33 | 1.48 ± 0.37 | 1.59 ± 0.46 | 1.74 ± 0.61 | 1.95 ± 0.81 | 2.17 ± 1.10 | 2.88 ± 1.92 | 0/7 | 6/7 |
| sample6m_2s_markov_cn0p05_flowfix (2s) (3) | April stress | 1.18 ± 0.35 | 1.13 ± 0.34 | 1.07 ± 0.33 | 1.02 ± 0.33 | 1.01 ± 0.32 | 1.00 ± 0.30 | 1.20 ± 0.41 | 7/7 | 7/7 |
| sample6m_1s_markov_cn0p05_flowfix (1s) (1) | June test | 1.51 | 1.55 | 1.66 | 1.76 | 1.79 | 1.94 | 2.12 | 0/7 | 6/7 |
| sample6m_1s_markov_cn0p05_flowfix (1s) (1) | April stress | 1.37 | 1.35 | 1.32 | 1.33 | 1.36 | 1.75 | 2.78 | 0/7 | 7/7 |
| sample6m_0p5s_markov_cn0p05_flowfix (0p5s) (1) | June test | 1.27 | 1.28 | 1.33 | 1.49 | 1.68 | 2.07 | 3.13 | 0/7 | 6/7 |
| sample6m_0p5s_markov_cn0p05_flowfix (0p5s) (1) | April stress | 2.43 | 2.38 | 2.23 | 1.95 | 2.08 | 2.26 | 3.27 | 0/7 | 7/7 |

## 2. Average Book Shape & Level-1 Queue

| Model (seeds) | Period | L1 Queue KS | L1 Queue W1 (lots) | Mean L1-10 Depth Ratio (Gen/Real) | Levels Inside Real Day Range (of 20) |
| --- | --- | ---: | ---: | ---: | ---: |
| sample6m_2s_markov_cn0p05_flowfix (2s) (3) | June test | 0.093 ± 0.085 | 24.1 ± 26.0 | 1.115 ± 0.195 | 18/20 |
| sample6m_2s_markov_cn0p05_flowfix (2s) (3) | April stress | 0.240 ± 0.029 | 32.7 ± 23.4 | 1.066 ± 0.480 | 20/20 |
| sample6m_1s_markov_cn0p05_flowfix (1s) (1) | June test | 0.051 | 9.0 | 1.009 | 20/20 |
| sample6m_1s_markov_cn0p05_flowfix (1s) (1) | April stress | 0.156 | 13.4 | 0.940 | 20/20 |
| sample6m_0p5s_markov_cn0p05_flowfix (0p5s) (1) | June test | 0.062 | 14.2 | 1.104 | 20/20 |
| sample6m_0p5s_markov_cn0p05_flowfix (0p5s) (1) | April stress | 0.191 | 18.5 | 0.848 | 20/20 |

## 3. VSTOXX Cross-Market Link (Spearman Correlation)

| Model (seeds) | Period | VSTOXX vs 64s RV (Real) | VSTOXX vs 64s RV (Gen) | VSTOXX vs Spread (Real) | VSTOXX vs Spread (Gen) | Same Sign |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| sample6m_2s_markov_cn0p05_flowfix (2s) (3) | June test | +0.139 | +0.260 ± 0.023 | +0.226 | +0.280 ± 0.073 | yes |
| sample6m_2s_markov_cn0p05_flowfix (2s) (3) | April stress | +0.668 | +0.738 ± 0.039 | +0.400 | +0.484 ± 0.240 | yes |
| sample6m_1s_markov_cn0p05_flowfix (1s) (1) | June test | +0.111 | +0.250 | +0.140 | +0.282 | yes |
| sample6m_1s_markov_cn0p05_flowfix (1s) (1) | April stress | +0.678 | +0.805 | +0.486 | +0.468 | yes |
| sample6m_0p5s_markov_cn0p05_flowfix (0p5s) (1) | June test | +0.149 | +0.261 | +0.125 | +0.315 | yes |
| sample6m_0p5s_markov_cn0p05_flowfix (0p5s) (1) | April stress | +0.666 | +0.781 | +0.492 | +0.817 | yes |
