# LOB GAN Evaluation — Split B3 (2s)

- **Config**: `sample6m_2s_markov_cn0p05_flowfix`
- **Run**: `sample6m_2s_markov_cn0p05_flowfix_splitB3_s42_20261203_085752` (`best.pt`, step `42,000`, val score `0.1259`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.27 ms / 64 s block (~0.11 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7310 | 0.0561 | **0.0000** | 0.0653 | **0.0009** | 0.4550 | 1.000 (0.872) | +0.060 (-0.291) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.5724 | 0.1080 | 0.0103 | 0.1002 | 0.0129 | 0.1712 | 0.689 (0.872) | -0.267 (-0.291) | 1.26% | 0.7% |
| k-NN (k=50) | **0.0825** | **0.0028** | 0.0057 | **0.0076** | 0.0071 | 0.1705 | **0.876** (0.872) | +0.240 (-0.291) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 42,000) | 0.1259 | 0.0096 | 0.0106 | 0.0101 | 0.0099 | **0.0796** | 0.864 (0.872) | **-0.285** (-0.291) | 0.65% | 19.7% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1891 | 0.4672 | 5.4179 | 0.1586 | 0.0428 | **4.18** | 0.4922 | 0.0545 | 0.3820 | 0.0363 | 0.165 / 0.435 / 1.097 | **0.835** / 0.615 / 0.325 |
| Gaussian VAR(1) | 0.1265 | 0.5390 | 0.2065 | 0.0553 | 0.0607 | 9.74 | 0.0632 | 0.0140 | 0.1750 | 0.0369 | 0.156 / 0.394 / 0.960 | 0.975 / 0.975 / 0.975 |
| k-NN (k=50) | **0.0207** | **0.0517** | **0.0147** | **0.0038** | 0.1268 | 20.37 | 0.1326 | 0.0277 | 0.0470 | 0.0139 | **0.139** / 0.337 / 0.857 | 0.925 / **0.915** / **0.845** |
| LOB GAN (sample6m_2s_markov_cn0p05_flowfix, step 42,000) | 0.0287 | 0.0661 | 0.0155 | 0.0043 | **0.0359** | 5.88 | **0.0366** | **0.0089** | **0.0448** | **0.0110** | 0.140 / **0.329** / **0.820** | 0.915 / **0.915** / 0.875 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0287 [0.0234, 0.0467], Volume KS = 0.0359 [0.0383, 0.0452]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0287 | 0.0359 | 0.0448 | 1.63 / 1.58 | 0.995 | 1.006 | 0.65% | 0 / 0 (of 4000) |
| 5min | 0.0340 | 0.0796 | 0.0750 | 3.68 / 3.42 | 0.994 | 1.005 | 0.64% | 0 / 0 (of 800) |
| 30min | 0.0614 | 0.1110 | 0.0825 | 8.88 / 7.73 | 1.072 | 0.998 | 0.63% | 0 / 0 (of 800) |
| 1h | 0.0384 | 0.0945 | 0.1338 | 12.87 / 9.73 | 1.087 | 1.005 | 0.63% | 0 / 0 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.05735 | 0.06840 | 1.193 |
| 4s | 0.05197 | 0.06006 | 1.156 |
| 10s | 0.04522 | 0.05142 | 1.137 |
| 30s | 0.03938 | 0.04466 | 1.134 |
| 60s | 0.03762 | 0.04284 | 1.139 |
| 120s | 0.03523 | 0.04207 | 1.194 |
| 300s | 0.03332 | 0.04103 | 1.231 |

_Test intervals inside the 0.80–1.25 ratio band: 7/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0428`, W1 = `9.84` lots; L1 queue p10/p50/p90 real = 52/177/316, gen = 42/167/331 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 185.8 | 173.5 | 0.934 | 178.0 | 183.6 | 1.031 |
| L2 | 376.5 | 366.5 | 0.973 | 371.2 | 368.6 | 0.993 |
| L3 | 385.7 | 387.6 | 1.005 | 383.3 | 377.7 | 0.985 |
| L4 | 362.6 | 366.6 | 1.011 | 364.4 | 362.4 | 0.995 |
| L5 | 345.1 | 354.6 | 1.027 | 344.0 | 350.3 | 1.018 |
| L6 | 330.7 | 342.2 | 1.035 | 327.7 | 334.5 | 1.021 |
| L7 | 315.0 | 326.1 | 1.035 | 313.2 | 317.1 | 1.013 |
| L8 | 296.6 | 312.9 | 1.055 | 293.2 | 300.8 | 1.026 |
| L9 | 291.2 | 307.7 | 1.057 | 290.9 | 299.0 | 1.028 |
| L10 | 291.6 | 309.6 | 1.062 | 287.3 | 301.2 | 1.048 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3487 | 0.3951 | 1.0177 | 1.0345 | 5709.9 | 5547.0 |
| 09:30-11:30 | 0.2898 | 0.3308 | 1.0121 | 1.0310 | 6430.4 | 6262.4 |
| 11:30-13:30 | 0.3316 | 0.3522 | 1.0201 | 1.0345 | 6228.2 | 6713.8 |
| 13:30-15:00 | 0.4163 | 0.4317 | 1.0155 | 1.0390 | 7143.1 | 7494.9 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 483 | +0.242 | +0.280 | +0.181 | +0.275 |
