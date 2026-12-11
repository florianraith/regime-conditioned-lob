# LOB GAN Evaluation — Split B2 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB2_s42_20261203_062344` (`best.pt`, step `46,000`, val score `0.0940`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.8610 | 0.0944 | **0.0026** | 0.0677 | 0.0021 | 0.4546 | 1.000 (0.866) | +0.149 (-0.301) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.5228 | 0.1059 | 0.0421 | 0.1191 | 0.0204 | 0.1908 | 0.652 (0.866) | **-0.249** (-0.301) | 1.26% | 0.8% |
| k-NN (k=50) | 0.1878 | 0.0201 | 0.0159 | 0.0287 | **0.0004** | 0.2822 | 0.821 (0.866) | +0.250 (-0.301) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 46,000) | **0.0940** | **0.0110** | 0.0088 | **0.0040** | 0.0007 | **0.0674** | **0.859** (0.866) | -0.231 (-0.301) | 0.49% | 15.0% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1760 | 0.4483 | 5.2049 | 0.1505 | **0.0424** | **4.40** | 0.4519 | 0.0437 | 0.3540 | 0.0716 | 0.092 / 0.325 / 1.025 | **0.900** / **0.695** / 0.350 |
| Gaussian VAR(1) | 0.1515 | 0.6334 | 0.2714 | 0.0704 | 0.0745 | 12.89 | 0.0846 | 0.0194 | 0.1982 | 0.0716 | 0.117 / 0.364 / 0.963 | 0.995 / 0.990 / 0.985 |
| k-NN (k=50) | 0.0779 | 0.2770 | 0.0687 | 0.0189 | 0.2007 | 35.83 | 0.3217 | 0.0782 | 0.1685 | 0.0437 | 0.083 / 0.288 / 0.865 | 0.965 / 0.970 / 0.950 |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 46,000) | **0.0190** | **0.0551** | **0.0125** | **0.0024** | 0.0612 | 11.20 | **0.0492** | **0.0118** | **0.0297** | **0.0124** | **0.076** / **0.258** / **0.767** | 0.970 / 0.945 / **0.895** |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0190 [0.0154, 0.0366], Volume KS = 0.0612 [0.0613, 0.0704]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0190 | 0.0612 | 0.0297 | 1.63 / 1.65 | 0.984 | 1.004 | 0.49% | 0 / 0 (of 4000) |
| 5min | 0.0338 | 0.1465 | 0.0825 | 3.83 / 3.79 | 0.953 | 1.004 | 0.52% | 0 / 0 (of 800) |
| 30min | 0.0894 | 0.2506 | 0.2075 | 10.21 / 11.29 | 0.889 | 1.012 | 0.55% | 0 / 0 (of 800) |
| 1h | 0.0780 | 0.2470 | 0.3037 | 16.51 / 13.58 | 0.925 | 1.008 | 0.57% | 0 / 0 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.05730 | 0.09012 | 1.573 |
| 4s | 0.05205 | 0.07929 | 1.523 |
| 10s | 0.04624 | 0.06926 | 1.498 |
| 30s | 0.04458 | 0.06226 | 1.397 |
| 60s | 0.04718 | 0.06008 | 1.273 |
| 120s | 0.04745 | 0.05903 | 1.244 |
| 300s | 0.04522 | 0.05989 | 1.325 |

_Test intervals inside the 0.80–1.25 ratio band: 1/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.2224`, W1 = `63.52` lots; L1 queue p10/p50/p90 real = 54/197/375, gen = 35/129/270 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 200.3 | 143.7 | 0.717 | 212.4 | 142.0 | 0.669 |
| L2 | 398.4 | 320.3 | 0.804 | 404.6 | 311.9 | 0.771 |
| L3 | 407.8 | 339.5 | 0.832 | 405.3 | 337.5 | 0.833 |
| L4 | 380.8 | 327.7 | 0.860 | 388.4 | 327.4 | 0.843 |
| L5 | 365.3 | 325.1 | 0.890 | 370.5 | 332.4 | 0.897 |
| L6 | 350.2 | 316.7 | 0.904 | 352.5 | 324.5 | 0.921 |
| L7 | 334.7 | 300.5 | 0.898 | 337.4 | 311.0 | 0.922 |
| L8 | 317.9 | 288.4 | 0.907 | 319.5 | 300.8 | 0.941 |
| L9 | 310.5 | 297.2 | 0.957 | 312.0 | 308.3 | 0.988 |
| L10 | 311.8 | 302.9 | 0.971 | 309.7 | 313.6 | 1.013 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3147 | 0.4177 | 1.0185 | 1.0348 | 6186.2 | 6023.1 |
| 09:30-11:30 | 0.2852 | 0.3766 | 1.0148 | 1.0330 | 6886.6 | 6072.7 |
| 11:30-13:30 | 0.3585 | 0.4105 | 1.0188 | 1.0428 | 6877.3 | 5729.3 |
| 13:30-15:00 | 0.4300 | 0.5468 | 1.0229 | 1.0543 | 7452.3 | 6172.9 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 484 | +0.139 | +0.225 | +0.139 | +0.240 |
