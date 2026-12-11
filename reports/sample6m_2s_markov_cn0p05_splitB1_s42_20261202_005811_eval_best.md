# LOB GAN Evaluation — Split B1 (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitB1_s42_20261202_005811` (`best.pt`, step `28,000`, val score `0.1515`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8841 | 0.1035 | **0.0021** | 0.1719 | **0.0028** | 0.4784 | 1.000 (0.663) | +0.002 (-0.313) | 0.03% | 1.4% |
| Gaussian VAR(1) | 0.2414 | 0.0229 | 0.0295 | 0.0446 | 0.0650 | 0.1103 | 0.749 (0.663) | -0.267 (-0.313) | 1.41% | 9.5% |
| k-NN (k=50) | 0.1631 | 0.0184 | 0.0082 | 0.0539 | 0.0151 | 0.1346 | 0.744 (0.663) | +0.379 (-0.313) | **0.01%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 28,000) | **0.1515** | **0.0036** | 0.0061 | **0.0120** | 0.0102 | **0.0472** | **0.672** (0.663) | **-0.287** (-0.313) | 2.17% | 54.5% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2522 | 1.3133 | 7.6553 | 0.2436 | **0.0323** | **4.02** | 0.3749 | 0.0280 | 0.4260 | 0.2709 | 0.325 / 0.863 / 2.590 | 0.680 / 0.450 / 0.175 |
| Gaussian VAR(1) | 0.0620 | 0.5840 | 0.2215 | 0.0267 | 0.0726 | 14.10 | 0.0503 | 0.0103 | 0.0570 | 0.2707 | 0.278 / 0.688 / 2.024 | 0.860 / **0.835** / 0.720 |
| k-NN (k=50) | 0.0368 | 0.4256 | 0.0233 | 0.0057 | 0.4025 | 89.94 | 0.4885 | 0.1202 | **0.0513** | 0.1825 | 0.276 / 0.688 / 2.031 | **0.850** / 0.850 / **0.795** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 28,000) | **0.0334** | **0.4153** | **0.0148** | **0.0038** | 0.0841 | 13.46 | **0.0387** | **0.0094** | 0.0670 | **0.1773** | **0.256** / **0.647** / **1.907** | 0.930 / 0.900 / **0.805** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0334 [0.0257, 0.0553], Volume KS = 0.0841 [0.0769, 0.0944]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0334 | 0.0841 | 0.0670 | 3.56 / 10.07 | 0.986 | 1.002 | 2.17% | 0 / 51 (of 4000) |
| 5min | 0.0439 | 0.2548 | 0.1000 | 8.40 / 13.85 | 0.967 | 1.026 | 3.83% | 0 / 213 (of 800) |
| 30min | 0.0739 | 0.4132 | 0.1113 | 22.23 / 18.64 | 1.163 | 1.091 | 8.67% | 0 / 345 (of 800) |
| 1h | 0.0448 | 0.4105 | 0.2213 | 35.85 / 23.65 | 1.239 | 1.077 | 8.51% | 0 / 306 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.24285 | 0.19073 | 0.785 |
| 4s | 0.23680 | 0.18783 | 0.793 |
| 10s | 0.23493 | 0.18364 | 0.782 |
| 30s | 0.22740 | 0.18044 | 0.793 |
| 60s | 0.24017 | 0.18102 | 0.754 |
| 120s | 0.27292 | 0.18481 | 0.677 |
| 300s | 0.24919 | 0.20264 | 0.813 |

_Test intervals inside the 0.80–1.25 ratio band: 1/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.2058`, W1 = `32.26` lots; L1 queue p10/p50/p90 real = 19/83/248, gen = 1/67/330 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 114.7 | 119.8 | 1.045 | 112.5 | 122.1 | 1.085 |
| L2 | 248.5 | 267.9 | 1.078 | 240.5 | 242.3 | 1.007 |
| L3 | 263.8 | 295.5 | 1.120 | 256.2 | 278.9 | 1.089 |
| L4 | 251.1 | 276.9 | 1.103 | 242.7 | 268.7 | 1.107 |
| L5 | 240.3 | 281.8 | 1.172 | 236.7 | 268.9 | 1.136 |
| L6 | 229.3 | 256.0 | 1.116 | 225.7 | 246.7 | 1.093 |
| L7 | 216.1 | 249.1 | 1.153 | 216.0 | 240.4 | 1.113 |
| L8 | 206.5 | 250.9 | 1.215 | 204.4 | 227.2 | 1.112 |
| L9 | 202.4 | 265.0 | 1.309 | 198.2 | 245.6 | 1.239 |
| L10 | 200.2 | 294.6 | 1.472 | 195.6 | 271.7 | 1.389 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.6368 | 0.6611 | 1.0520 | 1.1115 | 3724.0 | 3755.4 |
| 09:30-11:30 | 0.6487 | 0.5554 | 1.0436 | 1.1056 | 4352.0 | 5453.2 |
| 11:30-13:30 | 0.6434 | 0.5837 | 1.0646 | 1.1500 | 4149.2 | 4912.4 |
| 13:30-15:00 | 0.9077 | 0.7417 | 1.0794 | 1.1626 | 5028.4 | 5261.4 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 482 | +0.651 | +0.736 | +0.332 | +0.651 |
