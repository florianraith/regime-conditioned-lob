# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitA_s43_20261202_200922` (`best.pt`, step `62,000`, val score `0.0973`, seed `43`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | **0.885** (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 62,000) | **0.0973** | **0.0041** | 0.0107 | 0.0120 | 0.0119 | **0.0635** | 0.865 (0.877) | **-0.297** (-0.301) | 0.49% | 14.8% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | 0.0422 | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | 0.0859 | 0.0165 | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | 0.0247 | 0.0645 | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | 0.0483 | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 62,000) | **0.0222** | **0.0616** | 0.0136 | 0.0038 | **0.0341** | 6.00 | **0.0403** | **0.0096** | **0.0282** | **0.0082** | **0.093** / **0.331** / 0.694 | 0.950 / 0.910 / **0.895** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0222 [0.0223, 0.0392], Volume KS = 0.0341 [0.0357, 0.0427]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0222 | 0.0341 | 0.0282 | 1.56 / 1.47 | 0.998 | 1.006 | 0.49% | 0 / 0 (of 4000) |
| 5min | 0.0553 | 0.0790 | 0.1000 | 3.50 / 3.31 | 0.999 | 1.003 | 0.48% | 0 / 0 (of 800) |
| 30min | 0.0338 | 0.1001 | 0.0762 | 8.75 / 6.54 | 1.022 | 1.000 | 0.46% | 0 / 0 (of 800) |
| 1h | 0.0313 | 0.1135 | 0.1125 | 14.64 / 10.38 | 1.041 | 1.007 | 0.46% | 0 / 0 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0120 | 0.0119 | 0.865 (0.877) | 0.0222 | 0.0341 | 0.694 (0.895) | 0.0338 | 1.022 | 1.000 | 1.73 (48.6%) |
| Stress (April) | 0.0378 | 0.0182 | 0.634 (0.609) | 0.0626 | 0.0899 | 2.116 (0.815) | 0.0552 | 0.805 | 1.057 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.06595 | 1.233 | 0.43831 | 0.62842 | 1.434 |
| 4s | 0.04771 | 0.06000 | 1.258 | 0.45340 | 0.62951 | 1.388 |
| 10s | 0.04072 | 0.05333 | 1.310 | 0.48578 | 0.64092 | 1.319 |
| 30s | 0.03522 | 0.04835 | 1.373 | 0.52248 | 0.66243 | 1.268 |
| 60s | 0.03217 | 0.04747 | 1.476 | 0.55296 | 0.67981 | 1.229 |
| 120s | 0.03075 | 0.04598 | 1.496 | 0.61113 | 0.71452 | 1.169 |
| 300s | 0.02859 | 0.04978 | 1.741 | 0.59664 | 0.73093 | 1.225 |

_Test intervals inside the 0.80–1.25 ratio band: 1/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0405`, W1 = `7.46` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 43/168/320 lots
- **April Level-1 queue**: KS = `0.2662`, W1 = `16.59` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 167.9 | 0.925 | 179.4 | 184.2 | 1.027 |
| L2 | 365.8 | 354.0 | 0.968 | 365.2 | 364.0 | 0.997 |
| L3 | 374.6 | 373.7 | 0.998 | 373.4 | 371.6 | 0.995 |
| L4 | 349.8 | 348.4 | 0.996 | 352.0 | 350.8 | 0.996 |
| L5 | 333.1 | 332.1 | 0.997 | 332.1 | 334.4 | 1.007 |
| L6 | 318.8 | 318.1 | 0.998 | 314.6 | 319.1 | 1.014 |
| L7 | 301.2 | 301.8 | 1.002 | 302.0 | 304.8 | 1.009 |
| L8 | 282.8 | 285.7 | 1.010 | 281.7 | 284.0 | 1.008 |
| L9 | 278.6 | 277.5 | 0.996 | 278.2 | 277.4 | 0.997 |
| L10 | 279.1 | 281.4 | 1.009 | 272.4 | 276.6 | 1.015 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.3692 | 1.0205 | 1.0327 | 5302.4 | 5621.4 |
| 09:30-11:30 | 0.2914 | 0.3154 | 1.0176 | 1.0313 | 6004.9 | 5980.1 |
| 11:30-13:30 | 0.3080 | 0.3831 | 1.0170 | 1.0402 | 6237.4 | 6283.0 |
| 13:30-15:00 | 0.3951 | 0.3978 | 1.0134 | 1.0406 | 7052.6 | 6599.2 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.237 | +0.226 | +0.197 |
| Stress (April) | 477 | +0.668 | +0.763 | +0.400 | +0.243 |
