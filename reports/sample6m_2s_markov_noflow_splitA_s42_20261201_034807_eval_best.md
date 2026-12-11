# LOB GAN Evaluation — Split A (2s)

- **Config**: `sample6m_2s_markov_noflow`
- **Run**: `sample6m_2s_markov_noflow_splitA_s42_20261201_034807` (`best.pt`, step `94,000`, val score `0.2587`, seed `42`)
- **Parameters**: 2,161,966 (history GRU 0, G 1,305,901, D 856,065)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7483 | 0.0621 | **0.0006** | 0.0614 | **0.0007** | 0.4592 | 1.000 (0.877) | +0.002 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.4081 | 0.0500 | 0.0130 | 0.0562 | 0.0158 | 0.1838 | 0.787 (0.877) | -0.278 (-0.301) | 1.19% | 0.8% |
| k-NN (k=50) | **0.1201** | 0.0103 | 0.0081 | 0.0108 | 0.0048 | 0.1928 | 0.885 (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_noflow, step 94,000) | 0.2587 | **0.0077** | 0.0091 | **0.0104** | 0.0090 | **0.0542** | **0.872** (0.877) | **-0.308** (-0.301) | 1.27% | 27.4% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1781 | 0.4523 | 5.1898 | 0.1501 | **0.0422** | **3.59** | 0.5239 | 0.0529 | 0.3700 | 0.0445 | 0.105 / 0.425 / 0.902 | **0.885** / 0.605 / 0.370 |
| Gaussian VAR(1) | 0.0917 | 0.2974 | 0.1130 | 0.0257 | 0.0673 | 11.03 | **0.0859** | **0.0165** | 0.1445 | 0.0441 | 0.100 / 0.351 / 0.781 | 0.975 / 0.960 / 0.985 |
| k-NN (k=50) | **0.0247** | **0.0645** | **0.0115** | **0.0030** | 0.0815 | 12.30 | 0.1738 | 0.0314 | **0.0483** | **0.0229** | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / **0.910** |
| LOB GAN (sample6m_2s_markov_noflow, step 94,000) | 0.0693 | 0.2517 | 0.0643 | 0.0183 | 0.1160 | 22.02 | 0.0910 | 0.0250 | 0.1410 | 0.0474 | **0.095** / **0.338** / 0.796 | 0.935 / **0.890** / 0.960 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0693 [0.0610, 0.0850], Volume KS = 0.1160 [0.1130, 0.1227]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0693 | 0.1160 | 0.1410 | 2.74 / 1.47 | 0.879 | 1.034 | 1.27% | 0 / 0 (of 4000) |
| 5min | 0.1366 | 0.9026 | 0.4775 | 8.79 / 3.31 | 0.348 | 0.958 | 11.41% | 0 / 755 (of 800) |
| 30min | 0.1115 | 0.9709 | 0.2850 | 11.99 / 6.54 | 0.623 | 0.999 | 29.05% | 0 / 800 (of 800) |
| 1h | 0.1181 | 0.9293 | 0.5175 | 17.78 / 10.38 | 0.892 | 0.975 | 30.66% | 0 / 800 (of 800) |

## 4. April Stress Test (2025-03-31 to 2025-04-17) vs Test (June)

| Period | 1-Step `dm` KS | 1-Step `sp` KS | `P(dm=0)` Gen (Real) | 64s Price KS | 64s Vol KS | 64s CRPS 60s (Cov80) | 30m Final Price KS | 30m Depth Drift | 30m Spread Drift | Real 64s RV Med (Train Pct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 0.0104 | 0.0090 | 0.872 (0.877) | 0.0693 | 0.1160 | 0.796 (0.960) | 0.1115 | 0.623 | 0.999 | 1.73 (48.6%) |
| Stress (April) | 0.0258 | 0.0044 | 0.616 (0.609) | 0.0788 | 0.1486 | 2.661 (0.840) | 0.2303 | 1.018 | 0.981 | 3.39 (93.5%) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test, April stress on `30min` rollouts); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2s | 0.05350 | 0.02816 | 0.526 | 0.43831 | 0.05735 | 0.131 |
| 4s | 0.04771 | 0.02843 | 0.596 | 0.45340 | 0.05826 | 0.129 |
| 10s | 0.04072 | 0.02927 | 0.719 | 0.48578 | 0.06083 | 0.125 |
| 30s | 0.03522 | 0.03390 | 0.962 | 0.52248 | 0.06885 | 0.132 |
| 60s | 0.03217 | 0.03949 | 1.227 | 0.55296 | 0.08145 | 0.147 |
| 120s | 0.03075 | 0.04897 | 1.593 | 0.61113 | 0.10466 | 0.171 |
| 300s | 0.02859 | 0.06576 | 2.300 | 0.59664 | 0.14043 | 0.235 |

_Test intervals inside the 0.80–1.25 ratio band: 2/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.4776`, W1 = `272.36` lots; L1 queue p10/p50/p90 real = 51/176/312, gen = 1/110/798 lots
- **April Level-1 queue**: KS = `0.4711`, W1 = `280.39` lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 181.6 | 710.0 | 3.911 | 179.4 | 5.2 | 0.029 |
| L2 | 365.8 | 67.7 | 0.185 | 365.2 | 927.2 | 2.539 |
| L3 | 374.6 | 14.7 | 0.039 | 373.4 | 15.8 | 0.042 |
| L4 | 349.8 | 175.6 | 0.502 | 352.0 | 9.3 | 0.027 |
| L5 | 333.1 | 34.3 | 0.103 | 332.1 | 94.0 | 0.283 |
| L6 | 318.8 | 667.5 | 2.094 | 314.6 | 124.6 | 0.396 |
| L7 | 301.2 | 8.7 | 0.029 | 302.0 | 9.2 | 0.030 |
| L8 | 282.8 | 75.4 | 0.267 | 281.7 | 10.1 | 0.036 |
| L9 | 278.6 | 7.7 | 0.027 | 278.2 | 63.3 | 0.228 |
| L10 | 279.1 | 7.5 | 0.027 | 272.4 | 718.8 | 2.638 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3389 | 0.2328 | 1.0205 | 1.0311 | 5302.4 | 3540.1 |
| 09:30-11:30 | 0.2914 | 0.2457 | 1.0176 | 1.0487 | 6004.9 | 3738.5 |
| 11:30-13:30 | 0.3080 | 0.2522 | 1.0170 | 1.0566 | 6237.4 | 3768.9 |
| 13:30-15:00 | 0.3951 | 0.1993 | 1.0134 | 1.0511 | 7052.6 | 3963.1 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 470 | +0.139 | +0.324 | +0.226 | +0.316 |
| Stress (April) | 477 | +0.668 | +0.743 | +0.400 | +0.608 |
