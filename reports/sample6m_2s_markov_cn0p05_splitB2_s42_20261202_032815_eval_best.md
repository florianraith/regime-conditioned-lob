# LOB GAN Evaluation — Split B2 (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitB2_s42_20261202_032815` (`best.pt`, step `96,000`, val score `0.1474`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.25 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8610 | 0.0944 | **0.0026** | 0.0677 | 0.0021 | 0.4546 | 1.000 (0.866) | +0.149 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.5228 | 0.1059 | 0.0421 | 0.1191 | 0.0204 | 0.1908 | 0.652 (0.866) | **-0.249** (-0.301) | 1.26% | 0.8% |
| k-NN (k=50) | 0.1878 | 0.0201 | 0.0159 | 0.0287 | **0.0004** | 0.2822 | 0.821 (0.866) | +0.250 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 96,000) | **0.1474** | **0.0134** | 0.0055 | **0.0128** | 0.0069 | **0.0841** | **0.848** (0.866) | -0.238 (-0.301) | 0.88% | 26.8% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1760 | 0.4483 | 5.2049 | 0.1505 | **0.0424** | **4.40** | 0.4519 | 0.0437 | 0.3540 | 0.0716 | 0.092 / 0.325 / 1.025 | **0.900** / **0.695** / 0.350 |
| Gaussian VAR(1) | 0.1515 | 0.6334 | 0.2714 | 0.0704 | 0.0745 | 12.89 | 0.0846 | 0.0194 | 0.1982 | 0.0716 | 0.117 / 0.364 / 0.963 | 0.995 / 0.990 / 0.985 |
| k-NN (k=50) | 0.0779 | 0.2770 | 0.0687 | 0.0189 | 0.2007 | 35.83 | 0.3217 | 0.0782 | 0.1685 | 0.0437 | 0.083 / 0.288 / 0.865 | 0.965 / 0.970 / 0.950 |
| LOB GAN (sample6m_2s_markov_cn0p05, step 96,000) | **0.0300** | **0.0849** | **0.0162** | **0.0045** | 0.0601 | 10.01 | **0.0466** | **0.0119** | **0.0330** | **0.0171** | **0.077** / **0.259** / **0.776** | 0.970 / 0.955 / **0.905** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0300 [0.0243, 0.0497], Volume KS = 0.0601 [0.0600, 0.0705]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0300 | 0.0601 | 0.0330 | 1.72 / 1.65 | 1.001 | 1.011 | 0.88% | 0 / 0 (of 4000) |
| 5min | 0.0407 | 0.1319 | 0.0538 | 4.20 / 3.79 | 1.028 | 1.000 | 0.88% | 0 / 0 (of 800) |
| 30min | 0.0900 | 0.1829 | 0.1337 | 11.14 / 11.29 | 1.072 | 1.000 | 0.85% | 0 / 0 (of 800) |
| 1h | 0.0763 | 0.1861 | 0.1212 | 15.06 / 13.58 | 1.102 | 1.003 | 0.85% | 0 / 0 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.05730 | 0.09137 | 1.595 |
| 4s | 0.05205 | 0.08078 | 1.552 |
| 10s | 0.04624 | 0.06990 | 1.512 |
| 30s | 0.04458 | 0.06221 | 1.396 |
| 60s | 0.04718 | 0.06022 | 1.276 |
| 120s | 0.04745 | 0.05988 | 1.262 |
| 300s | 0.04522 | 0.06034 | 1.334 |

_Test intervals inside the 0.80–1.25 ratio band: 0/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.1511`, W1 = `43.73` lots; L1 queue p10/p50/p90 real = 54/197/375, gen = 36/145/313 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 200.3 | 162.8 | 0.813 | 212.4 | 162.5 | 0.765 |
| L2 | 398.4 | 379.5 | 0.953 | 404.6 | 371.1 | 0.917 |
| L3 | 407.8 | 408.2 | 1.001 | 405.3 | 400.3 | 0.988 |
| L4 | 380.8 | 390.4 | 1.025 | 388.4 | 385.1 | 0.992 |
| L5 | 365.3 | 386.8 | 1.059 | 370.5 | 384.8 | 1.038 |
| L6 | 350.2 | 373.8 | 1.067 | 352.5 | 372.4 | 1.056 |
| L7 | 334.7 | 357.8 | 1.069 | 337.4 | 360.9 | 1.069 |
| L8 | 317.9 | 354.9 | 1.116 | 319.5 | 358.4 | 1.121 |
| L9 | 310.5 | 381.9 | 1.230 | 312.0 | 376.6 | 1.207 |
| L10 | 311.8 | 387.8 | 1.244 | 309.7 | 388.1 | 1.253 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3147 | 0.4711 | 1.0185 | 1.0485 | 6186.2 | 6136.1 |
| 09:30-11:30 | 0.2852 | 0.3783 | 1.0148 | 1.0406 | 6886.6 | 6903.1 |
| 11:30-13:30 | 0.3585 | 0.4116 | 1.0188 | 1.0428 | 6877.3 | 7625.5 |
| 13:30-15:00 | 0.4300 | 0.4785 | 1.0229 | 1.0441 | 7452.3 | 8412.2 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 484 | +0.139 | +0.114 | +0.139 | +0.000 |
