# LOB GAN Evaluation — Split B0 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB0_s42_20261203_011832` (`best.pt`, step `22,000`, val score `0.0907`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7338 | 0.0704 | **0.0006** | 0.1203 | **0.0015** | 0.4741 | 1.000 (0.763) | -0.001 (-0.320) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.2693 | 0.0130 | 0.0146 | 0.0374 | 0.0270 | 0.0978 | 0.832 (0.763) | -0.246 (-0.320) | 1.11% | 1.4% |
| k-NN (k=50) | 0.1289 | 0.0124 | 0.0037 | 0.0217 | 0.0099 | 0.1436 | 0.791 (0.763) | +0.227 (-0.320) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 22,000) | **0.0907** | **0.0022** | 0.0034 | **0.0053** | 0.0065 | **0.0313** | **0.768** (0.763) | **-0.250** (-0.320) | 2.04% | 54.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.2447 | 0.7514 | 6.9974 | 0.2172 | **0.0328** | **4.43** | 0.6302 | 0.0570 | 0.4420 | 0.0779 | 0.215 / 0.693 / 1.670 | **0.780** / 0.465 / 0.195 |
| Gaussian VAR(1) | 0.0540 | 0.1869 | 0.0999 | 0.0115 | 0.0574 | 12.18 | 0.0541 | 0.0100 | 0.0563 | 0.0765 | 0.182 / 0.547 / 1.247 | 0.905 / 0.860 / **0.810** |
| k-NN (k=50) | 0.0421 | 0.1308 | 0.0168 | 0.0040 | 0.3114 | 64.51 | 0.3881 | 0.0900 | 0.0543 | 0.0338 | 0.175 / 0.533 / 1.260 | 0.940 / 0.850 / 0.835 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 22,000) | **0.0289** | **0.1171** | **0.0086** | **0.0023** | 0.0642 | 11.60 | **0.0425** | **0.0098** | **0.0400** | **0.0126** | **0.173** / **0.527** / **1.226** | 0.945 / **0.845** / 0.855 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0289 [0.0193, 0.0461], Volume KS = 0.0642 [0.0617, 0.0712]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0289 | 0.0642 | 0.0400 | 2.25 / 2.46 | 0.997 | 1.001 | 2.04% | 0 / 0 (of 4000) |
| 5min | 0.0314 | 0.1512 | 0.0862 | 5.14 / 5.61 | 1.008 | 1.005 | 2.08% | 0 / 0 (of 800) |
| 30min | 0.0315 | 0.1683 | 0.0650 | 13.77 / 11.38 | 1.059 | 1.003 | 2.05% | 0 / 1 (of 800) |
| 1h | 0.0493 | 0.1717 | 0.0763 | 18.79 / 15.89 | 1.086 | 1.005 | 2.02% | 0 / 0 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.11748 | 0.09917 | 0.844 |
| 4s | 0.10324 | 0.08847 | 0.857 |
| 10s | 0.09005 | 0.07782 | 0.864 |
| 30s | 0.08309 | 0.07079 | 0.852 |
| 60s | 0.07955 | 0.06987 | 0.878 |
| 120s | 0.07640 | 0.07125 | 0.933 |
| 300s | 0.07236 | 0.07441 | 1.028 |

_Test intervals inside the 0.80–1.25 ratio band: 7/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0260`, W1 = `7.23` lots; L1 queue p10/p50/p90 real = 38/148/337, gen = 34/150/322 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 169.7 | 165.6 | 0.976 | 172.5 | 167.7 | 0.972 |
| L2 | 389.6 | 356.7 | 0.916 | 392.8 | 371.5 | 0.946 |
| L3 | 427.1 | 392.0 | 0.918 | 423.8 | 386.1 | 0.911 |
| L4 | 418.8 | 401.3 | 0.958 | 420.5 | 382.1 | 0.909 |
| L5 | 417.3 | 441.6 | 1.058 | 417.8 | 393.7 | 0.942 |
| L6 | 402.7 | 434.0 | 1.078 | 400.5 | 403.0 | 1.006 |
| L7 | 386.7 | 436.1 | 1.128 | 385.1 | 405.6 | 1.053 |
| L8 | 383.8 | 457.5 | 1.192 | 383.4 | 427.9 | 1.116 |
| L9 | 400.6 | 465.0 | 1.161 | 400.8 | 427.1 | 1.066 |
| L10 | 417.5 | 452.0 | 1.083 | 418.2 | 412.0 | 0.985 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.5555 | 0.4955 | 1.0306 | 1.0385 | 6692.6 | 6505.4 |
| 09:30-11:30 | 0.4488 | 0.3941 | 1.0215 | 1.0306 | 7713.0 | 8120.8 |
| 11:30-13:30 | 0.4275 | 0.4177 | 1.0300 | 1.0361 | 7904.5 | 8165.0 |
| 13:30-15:00 | 0.5411 | 0.5105 | 1.0378 | 1.0426 | 8218.3 | 8117.7 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 489 | +0.391 | +0.581 | -0.015 | +0.629 |
