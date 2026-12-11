# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitA_s44_20261202_224430` (`best.pt`, step `98,000`, val score `0.0865`, seed `44`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 98,000) | **0.0865** | **0.0066** | 0.0102 | 0.0115 | 0.0091 | **0.0772** | **0.869** (0.877) | **-0.303** (-0.301) | 0.75% | 23.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 98,000) | 0.0295 | 0.0652 | 0.0145 | 0.0041 | **0.0357** | 5.40 | **0.0380** | **0.0093** | 0.0535 | **0.0106** | **0.093** / **0.326** / 0.720 | 0.950 / 0.910 / **0.880** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0295 [0.0226, 0.0475], Volume KS = 0.0357 [0.0375, 0.0448]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0295 | 0.0357 | 0.0535 | 1.54 / 1.47 | 0.998 | 1.002 | 0.75% | 0 / 0 (of 4000) |
| 5min | 0.0369 | 0.0672 | 0.0538 | 3.54 / 3.31 | 0.993 | 0.995 | 0.74% | 0 / 0 (of 800) |
| 30min | 0.0333 | 0.1048 | 0.0675 | 21.17 / 6.54 | 1.031 | 1.000 | 0.76% | 0 / 0 (of 800) |
| 1h | 0.0263 | 0.0872 | 0.0525 | 39.44 / 10.38 | 1.054 | 1.003 | 0.76% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0115 | 0.0091 | 0.869 (0.877) | 0.0295 | 0.0357 | 0.720 (0.880) | 0.0333 | 1.031 | 1.000 | 1.73 (48.6%) |
| Stress (April) | 0.0209 | 0.0119 | 0.630 (0.609) | 0.0530 | 0.0910 | 2.148 (0.795) | 0.0759 | 0.778 | 1.040 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.09665 | 1.806 | 0.43831 | 0.58541 | 1.336 |
| 4s | 0.04771 | 0.09103 | 1.908 | 0.45340 | 0.57607 | 1.271 |
| 10s | 0.04072 | 0.08614 | 2.115 | 0.48578 | 0.57839 | 1.191 |
| 30s | 0.03522 | 0.08590 | 2.439 | 0.52248 | 0.60231 | 1.153 |
| 60s | 0.03217 | 0.09265 | 2.880 | 0.55296 | 0.64539 | 1.167 |
| 120s | 0.03075 | 0.10565 | 3.436 | 0.61113 | 0.72580 | 1.188 |
| 300s | 0.02859 | 0.14577 | 5.099 | 0.59664 | 0.95217 | 1.596 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0483`, W1 = `10.84` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 40/168/329 lots
- **April Level-1 queue**: KS = `0.2441`, W1 = `21.92` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 169.7 | 0.935 | 179.4 | 185.3 | 1.033 |
| L2 | 365.8 | 354.0 | 0.968 | 365.2 | 361.4 | 0.990 |
| L3 | 374.6 | 375.0 | 1.001 | 373.4 | 370.1 | 0.991 |
| L4 | 349.8 | 348.6 | 0.997 | 352.0 | 351.4 | 0.998 |
| L5 | 333.1 | 334.3 | 1.004 | 332.1 | 336.2 | 1.012 |
| L6 | 318.8 | 322.8 | 1.012 | 314.6 | 321.4 | 1.021 |
| L7 | 301.2 | 308.3 | 1.024 | 302.0 | 302.6 | 1.002 |
| L8 | 282.8 | 291.9 | 1.032 | 281.7 | 286.7 | 1.017 |
| L9 | 278.6 | 285.5 | 1.025 | 278.2 | 279.8 | 1.006 |
| L10 | 279.1 | 286.9 | 1.028 | 272.4 | 284.6 | 1.045 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.3965 | 1.0205 | 1.0373 | 5302.4 | 5544.3 |
| 09:30-11:30 | 0.2914 | 0.3387 | 1.0176 | 1.0319 | 6004.9 | 5939.9 |
| 11:30-13:30 | 0.3080 | 0.5014 | 1.0170 | 1.0437 | 6237.4 | 6368.0 |
| 13:30-15:00 | 0.3951 | 0.5240 | 1.0134 | 1.0426 | 7052.6 | 6890.6 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.260 | +0.226 | +0.305 |
| Stress (April) | 477 | +0.668 | +0.758 | +0.400 | +0.488 |
