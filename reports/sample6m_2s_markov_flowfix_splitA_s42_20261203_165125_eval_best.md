# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_flowfix`
- **Run**: `sample6m_2s_markov_flowfix_splitA_s42_20261203_165125` (`best.pt`, step `6,000`, val score `0.1684`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | 0.0108 | 0.0048 | 0.1928 | 0.885 (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_flowfix, step 6,000) | 0.1684 | **0.0098** | 0.0181 | **0.0096** | 0.0144 | **0.0920** | **0.870** (0.877) | **-0.279** (-0.301) | 1.77% | 43.2% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | **0.0165** | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov_flowfix, step 6,000) | 0.0354 | 0.0863 | 0.0196 | 0.0055 | 0.1108 | 17.64 | **0.0817** | 0.0211 | 0.0648 | **0.0109** | **0.092** / **0.331** / 0.714 | 0.930 / 0.930 / 0.915 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0354 [0.0284, 0.0533], Volume KS = 0.1108 [0.1079, 0.1203]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0354 | 0.1108 | 0.0648 | 1.72 / 1.47 | 1.012 | 1.015 | 1.77% | 0 / 0 (of 4000) |
| 5min | 0.1258 | 0.4479 | 0.1412 | 4.53 / 3.31 | 1.191 | 1.118 | 2.24% | 0 / 44 (of 800) |
| 30min | 0.2004 | 0.6857 | 0.3037 | 17.76 / 6.54 | 1.056 | 1.721 | 10.49% | 0 / 199 (of 800) |
| 1h | 0.2273 | 0.7113 | 0.3525 | 34.31 / 10.38 | 1.083 | 2.442 | 13.96% | 4 / 225 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0096 | 0.0144 | 0.870 (0.877) | 0.0354 | 0.1108 | 0.714 (0.915) | 0.2004 | 1.056 | 1.721 | 1.73 (48.6%) |
| Stress (April) | 0.0386 | 0.0087 | 0.664 (0.609) | 0.0709 | 0.1266 | 2.173 (0.745) | 0.1764 | 1.601 | 1.600 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.08616 | 1.610 | 0.43831 | 0.10071 | 0.230 |
| 4s | 0.04771 | 0.08588 | 1.800 | 0.45340 | 0.09944 | 0.219 |
| 10s | 0.04072 | 0.08541 | 2.097 | 0.48578 | 0.09785 | 0.201 |
| 30s | 0.03522 | 0.08595 | 2.440 | 0.52248 | 0.09693 | 0.186 |
| 60s | 0.03217 | 0.08908 | 2.769 | 0.55296 | 0.09770 | 0.177 |
| 120s | 0.03075 | 0.09491 | 3.087 | 0.61113 | 0.10257 | 0.168 |
| 300s | 0.02859 | 0.11355 | 3.972 | 0.59664 | 0.12430 | 0.208 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.3980`, W1 = `169.16` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 1/292/666 lots
- **April Level-1 queue**: KS = `0.3112`, W1 = `146.11` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 196.7 | 1.083 | 179.4 | 441.0 | 2.458 |
| L2 | 365.8 | 399.9 | 1.093 | 365.2 | 13.9 | 0.038 |
| L3 | 374.6 | 197.3 | 0.527 | 373.4 | 552.6 | 1.480 |
| L4 | 349.8 | 432.7 | 1.237 | 352.0 | 382.3 | 1.086 |
| L5 | 333.1 | 435.8 | 1.308 | 332.1 | 34.2 | 0.103 |
| L6 | 318.8 | 89.4 | 0.280 | 314.6 | 446.1 | 1.418 |
| L7 | 301.2 | 682.3 | 2.265 | 302.0 | 65.0 | 0.215 |
| L8 | 282.8 | 257.6 | 0.911 | 281.7 | 616.6 | 2.189 |
| L9 | 278.6 | 418.2 | 1.501 | 278.2 | 299.5 | 1.077 |
| L10 | 279.1 | 485.5 | 1.740 | 272.4 | 130.5 | 0.479 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.4238 | 1.0205 | 1.9036 | 5302.4 | 6626.2 |
| 09:30-11:30 | 0.2914 | 0.4101 | 1.0176 | 1.8420 | 6004.9 | 6441.8 |
| 11:30-13:30 | 0.3080 | 0.4147 | 1.0170 | 1.7495 | 6237.4 | 6651.1 |
| 13:30-15:00 | 0.3951 | 0.4143 | 1.0134 | 1.9081 | 7052.6 | 6632.4 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.211 | +0.226 | +0.296 |
| Stress (April) | 477 | +0.668 | +0.652 | +0.400 | +0.642 |
