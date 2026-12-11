# LOB GAN Evaluation — Split B1 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB1_s42_20261203_035110` (`best.pt`, step `40,000`, val score `0.1261`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.24 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8841 | 0.1035 | **0.0021** | 0.1719 | **0.0028** | 0.4784 | 1.000 (0.663) | +0.002 (-0.313) | 0.03% | 1.4% |
| Gaussian VAR(1) | 0.2414 | 0.0229 | 0.0295 | 0.0446 | 0.0650 | 0.1103 | 0.749 (0.663) | -0.267 (-0.313) | 1.41% | 9.5% |
| k-NN (k=50) | 0.1631 | 0.0184 | 0.0082 | 0.0539 | 0.0151 | 0.1346 | 0.744 (0.663) | +0.379 (-0.313) | **0.01%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 40,000) | **0.1261** | **0.0064** | 0.0050 | **0.0089** | 0.0109 | **0.0396** | **0.667** (0.663) | **-0.280** (-0.313) | 1.16% | 28.6% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2522 | 1.3133 | 7.6553 | 0.2436 | **0.0323** | **4.02** | 0.3749 | 0.0280 | 0.4260 | 0.2709 | 0.325 / 0.863 / 2.590 | 0.680 / 0.450 / 0.175 |
| Gaussian VAR(1) | 0.0620 | 0.5840 | 0.2215 | 0.0267 | 0.0726 | 14.10 | 0.0503 | 0.0103 | 0.0570 | 0.2707 | 0.278 / 0.688 / 2.024 | 0.860 / **0.835** / 0.720 |
| k-NN (k=50) | 0.0368 | 0.4256 | 0.0233 | 0.0057 | 0.4025 | 89.94 | 0.4885 | 0.1202 | **0.0513** | 0.1825 | 0.276 / 0.688 / 2.031 | **0.850** / 0.850 / 0.795 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 40,000) | **0.0353** | **0.4130** | **0.0170** | **0.0043** | 0.0651 | 13.75 | **0.0421** | **0.0101** | 0.0650 | **0.1800** | **0.254** / **0.659** / **1.960** | 0.930 / 0.910 / **0.800** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0353 [0.0270, 0.0484], Volume KS = 0.0651 [0.0647, 0.0739]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0353 | 0.0651 | 0.0650 | 3.53 / 10.07 | 0.998 | 1.000 | 1.16% | 0 / 3 (of 4000) |
| 5min | 0.0616 | 0.1348 | 0.1237 | 8.54 / 13.85 | 1.004 | 0.995 | 1.36% | 0 / 48 (of 800) |
| 30min | 0.0745 | 0.1743 | 0.2150 | 24.41 / 18.64 | 1.045 | 1.006 | 1.87% | 0 / 88 (of 800) |
| 1h | 0.0548 | 0.1829 | 0.2950 | 36.66 / 23.65 | 1.097 | 1.002 | 1.49% | 0 / 44 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.24285 | 0.21634 | 0.891 |
| 4s | 0.23680 | 0.20918 | 0.883 |
| 10s | 0.23493 | 0.20098 | 0.855 |
| 30s | 0.22740 | 0.19382 | 0.852 |
| 60s | 0.24017 | 0.19295 | 0.803 |
| 120s | 0.27292 | 0.19776 | 0.725 |
| 300s | 0.24919 | 0.21044 | 0.845 |

_Test intervals inside the 0.80–1.25 ratio band: 6/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0645`, W1 = `15.79` lots; L1 queue p10/p50/p90 real = 19/83/248, gen = 10/75/220 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 114.7 | 96.2 | 0.839 | 112.5 | 99.4 | 0.883 |
| L2 | 248.5 | 209.6 | 0.844 | 240.5 | 221.9 | 0.923 |
| L3 | 263.8 | 231.1 | 0.876 | 256.2 | 246.6 | 0.963 |
| L4 | 251.1 | 238.5 | 0.950 | 242.7 | 234.1 | 0.965 |
| L5 | 240.3 | 252.7 | 1.051 | 236.7 | 244.0 | 1.031 |
| L6 | 229.3 | 237.5 | 1.036 | 225.7 | 237.2 | 1.051 |
| L7 | 216.1 | 229.6 | 1.063 | 216.0 | 232.7 | 1.077 |
| L8 | 206.5 | 230.4 | 1.116 | 204.4 | 227.0 | 1.111 |
| L9 | 202.4 | 241.9 | 1.196 | 198.2 | 259.9 | 1.311 |
| L10 | 200.2 | 276.5 | 1.381 | 195.6 | 281.0 | 1.437 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.6368 | 0.7338 | 1.0520 | 1.0461 | 3724.0 | 3738.4 |
| 09:30-11:30 | 0.6487 | 0.6062 | 1.0436 | 1.0404 | 4352.0 | 4695.6 |
| 11:30-13:30 | 0.6434 | 0.6402 | 1.0646 | 1.0546 | 4149.2 | 4588.0 |
| 13:30-15:00 | 0.9077 | 0.7107 | 1.0794 | 1.0707 | 5028.4 | 4829.8 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 482 | +0.651 | +0.766 | +0.332 | +0.502 |
