# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_cn0p05_flowfix_gapz`
- **Run**: `sample6m_2s_cn0p05_flowfix_gapz_splitA_s43_20261209_101827` (`best.pt`, step `10,000`, val score `0.1811`, seed `43`)
- **Parameters**: 2,331,310 (history GRU 67,200, G 1,339,949, D 924,161)
- **Simulation speed**: 1.25 ms / 64 s block (~0.53 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | **0.00%** | 0.1% |
| Gaussian VAR(1) | 0.4100 | 0.0499 | 0.0130 | 0.0561 | 0.0158 | 0.1840 | 0.787 (0.877) | **-0.278** (-0.301) | 1.19% | 0.9% |
| k-NN (k=50) | **0.1273** | **0.0101** | 0.0080 | **0.0105** | 0.0031 | 0.1925 | **0.884** (0.877) | +0.251 (-0.301) | 0.01% | **0.0%** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 10,000) | 0.1811 | 0.0106 | 0.0221 | 0.0141 | 0.0198 | **0.0942** | 0.860 (0.877) | **-0.278** (-0.301) | 0.92% | 20.1% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1725 | 0.4429 | 5.1548 | 0.1485 | **0.0353** | **2.18** | 0.2262 | 0.0340 | 0.3500 | 0.0459 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0841 | 0.3091 | 0.1147 | 0.0267 | 0.0643 | 10.78 | 0.0589 | 0.0120 | 0.1289 | 0.0447 | 0.099 / 0.350 / 0.777 | 0.975 / 0.965 / 0.980 |
| k-NN (k=50) | **0.0158** | **0.0377** | **0.0042** | **0.0011** | 0.0853 | 13.08 | 0.1649 | 0.0285 | **0.0362** | 0.0227 | **0.092** / 0.339 / **0.688** | 0.925 / **0.915** / **0.920** |
| LOB GAN (sample6m_2s_cn0p05_flowfix_gapz, step 10,000) | 0.0369 | 0.0924 | 0.0189 | 0.0051 | 0.0670 | 10.05 | **0.0392** | **0.0097** | 0.0612 | **0.0125** | 0.095 / **0.331** / 0.715 | 0.935 / 0.935 / **0.920** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0369 [0.0324, 0.0443], Volume KS = 0.0670 [0.0656, 0.0697]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0369 | 0.0670 | 0.0612 | 1.74 / 1.53 | 1.013 | 1.004 | 0.92% | 0 / 0 (of 40000) |
| 5min | 0.0628 | 0.1859 | 0.1412 | 4.14 / 3.19 | 1.084 | 0.997 | 1.02% | 0 / 0 (of 4000) |
| 30min | 0.0553 | 0.4886 | 0.2492 | 10.23 / 7.32 | 1.424 | 0.993 | 1.04% | 0 / 0 (of 4000) |
| 1h | 0.0585 | 0.5449 | 0.2970 | 14.26 / 10.13 | 1.562 | 0.990 | 1.04% | 0 / 0 (of 4000) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0141 | 0.0198 | 0.860 (0.877) | 0.0369 | 0.0670 | 0.715 (0.920) | 0.0553 | 1.424 | 0.993 | 1.73 (48.6%) |
| Stress (April) | 0.0227 | 0.0211 | 0.591 (0.609) | 0.0249 | 0.1373 | 2.074 (0.830) | 0.0700 | 2.076 | 0.966 | 3.46 (94.3%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05598 | 0.07472 | 1.335 | 0.35316 | 0.13581 | 0.385 |
| 4s | 0.04999 | 0.06885 | 1.377 | 0.34689 | 0.12789 | 0.369 |
| 10s | 0.04334 | 0.06192 | 1.429 | 0.35041 | 0.11860 | 0.338 |
| 30s | 0.03728 | 0.05740 | 1.540 | 0.36140 | 0.11438 | 0.316 |
| 60s | 0.03485 | 0.05667 | 1.626 | 0.38638 | 0.11428 | 0.296 |
| 120s | 0.03310 | 0.05692 | 1.720 | 0.42382 | 0.11536 | 0.272 |
| 300s | 0.03026 | 0.05754 | 1.901 | 0.44491 | 0.11996 | 0.270 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.2156`, W1 = `67.29` lots; L1 queue p10/p50/p90 real = 51/174/311, gen = 61/225/463 lots
- **April Level-1 queue**: KS = `0.3931`, W1 = `117.27` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.4 | 232.5 | 1.282 | 175.8 | 259.2 | 1.474 |
| L2 | 364.9 | 465.1 | 1.275 | 361.3 | 481.4 | 1.332 |
| L3 | 373.0 | 473.0 | 1.268 | 372.1 | 486.9 | 1.309 |
| L4 | 348.0 | 421.4 | 1.211 | 351.0 | 434.7 | 1.239 |
| L5 | 331.0 | 412.9 | 1.247 | 330.6 | 439.3 | 1.329 |
| L6 | 317.8 | 390.5 | 1.229 | 313.0 | 435.4 | 1.391 |
| L7 | 301.6 | 376.3 | 1.248 | 299.9 | 427.2 | 1.424 |
| L8 | 283.3 | 376.8 | 1.330 | 280.4 | 450.6 | 1.607 |
| L9 | 278.7 | 399.3 | 1.433 | 277.4 | 493.4 | 1.779 |
| L10 | 279.6 | 431.2 | 1.542 | 272.3 | 488.9 | 1.796 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3462 | 0.4177 | 1.0204 | 1.0454 | 5367.4 | 7155.5 |
| 09:30-11:30 | 0.2955 | 0.3762 | 1.0160 | 1.0413 | 5992.1 | 8610.1 |
| 11:30-13:30 | 0.3233 | 0.3683 | 1.0186 | 1.0408 | 6144.0 | 8898.1 |
| 13:30-15:00 | 0.3958 | 0.3939 | 1.0135 | 1.0420 | 7106.4 | 8621.7 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 1900 | +0.195 | +0.400 | +0.151 | +0.168 |
| Stress (April) | 1904 | +0.664 | +0.812 | +0.389 | +0.603 |
