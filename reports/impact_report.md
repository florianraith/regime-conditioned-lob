# Market-Impact Experiment Report (Task 3)

- **Clock & horizons**: 2 s snapshot grid; horizons `h = 0, 2, 6, 10, 30, 60 s` (steps `0, 1, 3, 5, 15, 30`).
- **Simulated sizes**: `q = 1, 2, 5, 10, 20, 50, 100, 200, 500` lots, buy and sell, paired with baseline via common random numbers (CRN).
- **Extrapolation rule**: buckets at `q >= 100` lots or with `< 200` real events are marked as **extrapolation** and excluded from the real-vs-simulated validation pass rule.

## 1. Summary of Tests 1–9

| # | Test | June test | April stress | Notes |
| ---: | --- | --- | --- | --- |
| 1 | Concavity ($\delta < 1$, 95% CI $< 1$) | FAIL ($\delta_{60}=1.027$) | FAIL ($\delta_{60}=0.972$) | Log-log OLS across $q$, start-clustered bootstrap CI |
| 2 | Aggressive > Passive (every $h$) | PASS | PASS | $q \ge L_1$ vs $q < 0.25 L_1$ |
| 3 | Depth (deep < shallow, every $h$) | PASS | PASS | Opposite-side L1–5 depth terciles |
| 4 | Decay ($I_{60}/I_0$) | Reported (sim=1.99, real=1.22) | Reported (sim=1.28, real=1.09) | Core median ratio vs validated real buckets |
| 5 | Buy/Sell symmetry | PASS (med rel=0.078) | PASS (med rel=0.230) | Median relative diff for $q \ge 5$ |
| 6 | Sim inside real 95% band ($n \ge 200$) | FAIL (0/36) | FAIL (0/36) | Validated buckets only ($<100$ lots, $n \ge 200$) |
| 7 | Crisis > Calm (April > June) | — | PASS (sim ratio=2.64, real=1.36) | Median $I_{\mathrm{April}}/I_{\mathrm{June}}$ at 60 s |
| 8 | Seed stability (3 seeds) | PASS (n=3, med CV=0.027) | PASS (n=3, med CV=0.041) | Cross-seed CV across $(q, h)$ |
| 9 | Book-only share (60 s) | Reported (tot=0.95, dyn=0.83) | Reported (tot=1.00, dyn=1.00) | Total $I_{\mathrm{bo}}/I_{\mathrm{full}}$ and post-step share |

## 2. Concavity Exponents by Horizon (Test 1)

| Period | Horizon | Sim $\delta$ (95% CI) | Sim $\delta$ ($q<100$) | Real $\delta$ (95% CI) | Pass |
| --- | ---: | --- | ---: | --- | --- |
| June test | 0s | 1.136 [1.048, 1.286] | 1.051 | 0.723 [0.687, 0.761] | FAIL |
| June test | 2s | 1.350 [1.226, 1.570] | 1.530 | 0.538 [0.518, 0.556] | FAIL |
| June test | 6s | 1.070 [1.032, 1.121] | 1.091 | 0.474 [0.456, 0.493] | FAIL |
| June test | 10s | 1.029 [0.991, 1.078] | 1.043 | 0.449 [0.433, 0.465] | FAIL |
| June test | 30s | 1.002 [0.951, 1.078] | 0.997 | 0.432 [0.404, 0.461] | FAIL |
| June test | 60s | 1.027 [0.943, 1.199] | 1.043 | 0.440 [0.404, 0.481] | FAIL |
| April stress | 0s | 1.078 [1.029, 1.146] | 1.148 | 0.625 [0.576, 0.672] | FAIL |
| April stress | 2s | 1.039 [1.002, 1.085] | 1.128 | 0.557 [0.507, 0.611] | FAIL |
| April stress | 6s | 0.989 [0.954, 1.029] | 1.055 | 0.532 [0.474, 0.586] | FAIL |
| April stress | 10s | 0.983 [0.947, 1.025] | 1.041 | 0.517 [0.455, 0.568] | FAIL |
| April stress | 30s | 0.965 [0.921, 1.031] | 0.998 | 0.505 [0.433, 0.583] | FAIL |
| April stress | 60s | 0.972 [0.907, 1.090] | 1.000 | 0.523 [0.417, 0.654] | FAIL |

## 3. Simulated vs Real Impact by Size Bucket (Test 6, 60 s)

| Period | Bucket | Real $n$ | Mean $|Q|$ | Real 60 s (95% CI) | Sim 60 s (interp) | In Band | Tag |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| June test | 1 | 18,190 | 1.0 | +0.0877 [+0.0644, +0.1143] | +0.0015 | No | Validated |
| June test | 2-4 | 14,443 | 2.7 | +0.1348 [+0.0986, +0.1783] | +0.0041 | No | Validated |
| June test | 5-9 | 9,174 | 6.6 | +0.2132 [+0.1775, +0.2504] | +0.0102 | No | Validated |
| June test | 10-24 | 13,109 | 15.7 | +0.2692 [+0.2350, +0.3051] | +0.0243 | No | Validated |
| June test | 25-49 | 9,197 | 34.8 | +0.4606 [+0.4056, +0.5267] | +0.0579 | No | Validated |
| June test | 50-99 | 6,853 | 68.5 | +0.5383 [+0.5031, +0.5679] | +0.1105 | No | Validated |
| June test | 100-249 | 3,924 | 144.6 | +0.6311 [+0.5679, +0.6964] | +0.2341 | No | **Extrapolation** |
| June test | 250+ | 551 | 380.6 | +1.3866 [+1.1732, +1.6430] | +0.6059 | No | **Extrapolation** |
| April stress | 1 | 15,161 | 1.0 | +0.1077 [+0.0423, +0.1809] | +0.0044 | No | Validated |
| April stress | 2-4 | 20,743 | 2.9 | +0.1714 [+0.1050, +0.2334] | +0.0120 | No | Validated |
| April stress | 5-9 | 19,826 | 6.8 | +0.2581 [+0.2056, +0.3017] | +0.0273 | No | Validated |
| April stress | 10-24 | 32,133 | 15.9 | +0.3883 [+0.3366, +0.4466] | +0.0690 | No | Validated |
| April stress | 25-49 | 21,659 | 34.9 | +0.6897 [+0.5782, +0.7948] | +0.1558 | No | Validated |
| April stress | 50-99 | 14,522 | 69.4 | +0.7962 [+0.6499, +0.9245] | +0.2847 | No | Validated |
| April stress | 100-249 | 7,725 | 147.9 | +1.3588 [+0.8424, +1.9896] | +0.5533 | No | **Extrapolation** |
| April stress | 250+ | 1,540 | 377.7 | +2.4289 [+1.5494, +3.3354] | +1.3584 | No | **Extrapolation** |

## 4. Out-of-Range Book & Flow Percentiles After Injection

| Period | Size $q$ | Capped (%) | Spread mean pct | Spread p95 pct | Spread >p99 (%) | L1 vol mean pct | $|Q|$ >p99 (%) | Tag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| June test | 1 | 0.00 | 1.9 | 0.0 | 0.00 | 46.5 | 0.68 | Core |
| June test | 2 | 0.00 | 2.0 | 0.0 | 0.00 | 46.3 | 0.65 | Core |
| June test | 5 | 0.00 | 2.4 | 0.0 | 0.00 | 45.9 | 0.65 | Core |
| June test | 10 | 0.00 | 3.0 | 0.0 | 0.00 | 45.0 | 0.62 | Core |
| June test | 20 | 0.00 | 4.6 | 49.1 | 0.03 | 43.8 | 0.57 | Core |
| June test | 50 | 0.00 | 11.4 | 98.1 | 0.12 | 41.6 | 0.68 | Core |
| June test | 100 | 0.00 | 27.2 | 98.1 | 0.18 | 42.1 | 1.23 | **Extrapolation** |
| June test | 200 | 0.03 | 58.8 | 98.1 | 1.12 | 45.2 | 92.20 | **Extrapolation** |
| June test | 500 | 0.05 | 98.4 | 100.0 | 42.43 | 47.7 | 99.95 | **Extrapolation** |
| April stress | 1 | 0.00 | 6.2 | 98.1 | 0.12 | 22.7 | 1.47 | Core |
| April stress | 2 | 0.00 | 6.7 | 98.1 | 0.12 | 22.6 | 1.47 | Core |
| April stress | 5 | 0.00 | 7.9 | 98.1 | 0.12 | 22.2 | 1.52 | Core |
| April stress | 10 | 0.00 | 11.0 | 98.1 | 0.15 | 21.9 | 1.47 | Core |
| April stress | 20 | 0.00 | 19.3 | 98.1 | 0.43 | 22.0 | 1.60 | Core |
| April stress | 50 | 0.03 | 43.7 | 98.1 | 1.62 | 23.9 | 1.93 | Core |
| April stress | 100 | 0.03 | 68.8 | 100.0 | 11.97 | 27.6 | 3.38 | **Extrapolation** |
| April stress | 200 | 0.07 | 88.0 | 100.0 | 41.15 | 28.8 | 80.90 | **Extrapolation** |
| April stress | 500 | 0.52 | 99.5 | 100.0 | 84.30 | 29.4 | 99.75 | **Extrapolation** |

## 5. 64 s Rollout Drift Recheck (from `eval_best.json`)

| Run | Period | Ret mean (real / gen) | Ret std ratio (gen/real) | Depth drift (end/start) | Spread drift (end/start) | Blow-up (%) | Proj rate (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sample6m_2s_markov_cn0p05_flowfix_splitA_s42_20261202_173450` | June test | -0.049 / +0.037 | 1.050 | 1.010 | 1.000 | 0.00 | 2.03 |
| `sample6m_2s_markov_cn0p05_flowfix_splitA_s42_20261202_173450` | April stress | -0.256 / -0.072 | 1.169 | 1.022 | 1.027 | 0.00 | 3.63 |
| `sample6m_2s_markov_cn0p05_flowfix_splitA_s43_20261202_200922` | June test | -0.049 / -0.024 | 1.067 | 0.998 | 1.006 | 0.00 | 0.49 |
| `sample6m_2s_markov_cn0p05_flowfix_splitA_s43_20261202_200922` | April stress | -0.256 / +0.196 | 1.090 | 0.961 | 1.009 | 0.00 | 1.16 |
| `sample6m_2s_markov_cn0p05_flowfix_splitA_s44_20261202_224430` | June test | -0.049 / +0.074 | 1.048 | 0.998 | 1.002 | 0.00 | 0.75 |
| `sample6m_2s_markov_cn0p05_flowfix_splitA_s44_20261202_224430` | April stress | -0.256 / +0.247 | 1.111 | 0.960 | 1.012 | 0.00 | 1.51 |

## 6. Trade-Level Empirical Check (`trades_table` + 0.5 s Mid)

| Period | Bucket | 2 s Grid $n$ | 2 s Grid $I_{60}$ | Trade-Level $n$ | Trade-Level $I_{60}$ |
| --- | --- | ---: | ---: | ---: | ---: |
| June test | 1 | 18,190 | +0.0877 | 105,005 | +0.3220 |
| June test | 2-4 | 14,443 | +0.1348 | 70,596 | +0.3583 |
| June test | 5-9 | 9,174 | +0.2132 | 31,903 | +0.4067 |
| June test | 10-24 | 13,109 | +0.2692 | 33,539 | +0.4570 |
| June test | 25-49 | 9,197 | +0.4606 | 15,021 | +0.5079 |
| June test | 50-99 | 6,853 | +0.5383 | 8,538 | +0.5816 |
| June test | 100-249 | 3,924 | +0.6311 | 3,924 | +0.5405 |
| June test | 250+ | 551 | +1.3866 | 442 | +1.2410 |
| April stress | 1 | 15,161 | +0.1077 | 423,007 | +0.4240 |
| April stress | 2-4 | 20,743 | +0.1714 | 298,202 | +0.3999 |
| April stress | 5-9 | 19,826 | +0.2581 | 147,717 | +0.4644 |
| April stress | 10-24 | 32,133 | +0.3883 | 108,894 | +0.5556 |
| April stress | 25-49 | 21,659 | +0.6897 | 37,025 | +0.7665 |
| April stress | 50-99 | 14,522 | +0.7962 | 19,420 | +0.8192 |
| April stress | 100-249 | 7,725 | +1.3588 | 8,480 | +1.0241 |
| April stress | 250+ | 1,540 | +2.4289 | 936 | +1.8894 |

