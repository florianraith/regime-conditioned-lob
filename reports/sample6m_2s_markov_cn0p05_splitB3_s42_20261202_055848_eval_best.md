# LOB GAN Evaluation — Split B3 (2s)

- **Config**: `sample6m_2s_markov_cn0p05`
- **Run**: `sample6m_2s_markov_cn0p05_splitB3_s42_20261202_055848` (`best.pt`, step `58,000`, val score `0.1631`, seed `42`)
- **Parameters**: 2,165,806 (history GRU 0, G 1,307,181, D 858,625)
- **Simulation speed**: 0.23 ms / 64 s block (~0.10 s / full session batched)

## 1. Baselines vs LOB GAN — Validation & Test One-Step Realism

| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.7310 | 0.0561 | **0.0000** | 0.0653 | **0.0009** | 0.4550 | 1.000 (0.872) | +0.060 (-0.291) | 0.01% | 0.2% |
| Gaussian VAR(1) | 0.5724 | 0.1080 | 0.0103 | 0.1002 | 0.0129 | 0.1712 | 0.689 (0.872) | -0.267 (-0.291) | 1.26% | 0.7% |
| k-NN (k=50) | **0.0825** | **0.0028** | 0.0057 | 0.0076 | 0.0071 | 0.1705 | **0.876** (0.872) | +0.240 (-0.291) | **0.00%** | **0.0%** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 58,000) | 0.1631 | 0.0057 | 0.0085 | **0.0067** | 0.0086 | **0.0774** | **0.868** (0.872) | **-0.277** (-0.291) | 0.48% | 15.2% |

## 2. Baselines vs LOB GAN — Test 64 s Block Realism & Forecasting (June)

| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.1891 | 0.4672 | 5.4179 | 0.1586 | 0.0428 | **4.18** | 0.4922 | 0.0545 | 0.3820 | 0.0363 | 0.165 / 0.435 / 1.097 | **0.835** / 0.615 / 0.325 |
| Gaussian VAR(1) | 0.1265 | 0.5390 | 0.2065 | 0.0553 | 0.0607 | 9.74 | 0.0632 | 0.0140 | 0.1750 | 0.0369 | 0.156 / 0.394 / 0.960 | 0.975 / 0.975 / 0.975 |
| k-NN (k=50) | **0.0207** | **0.0517** | **0.0147** | **0.0038** | 0.1268 | 20.37 | 0.1326 | 0.0277 | 0.0470 | **0.0139** | 0.139 / 0.337 / 0.857 | 0.925 / **0.915** / **0.845** |
| LOB GAN (sample6m_2s_markov_cn0p05, step 58,000) | 0.0277 | 0.0549 | 0.0156 | 0.0043 | **0.0403** | 6.72 | **0.0406** | **0.0094** | **0.0445** | 0.0185 | **0.138** / **0.332** / **0.824** | 0.920 / 0.920 / 0.870 |

_LOB GAN 95% bootstrap CIs (over test contexts): Price KS = 0.0277 [0.0207, 0.0461], Volume KS = 0.0403 [0.0414, 0.0498]._

## 3. Long-Horizon Stability — Test (June)

| Horizon | Final-64s Price KS | Final-64s Vol KS | Horizon Ret KS | Horizon Ret Std (Gen / Real) | Depth Drift (End/Start) | Spread Drift (End/Start) | Proj % | Blow-up / Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64s | 0.0277 | 0.0403 | 0.0445 | 1.61 / 1.58 | 0.994 | 1.006 | 0.48% | 0 / 0 (of 4000) |
| 5min | 0.0337 | 0.1066 | 0.0638 | 3.70 / 3.42 | 0.979 | 1.003 | 0.48% | 0 / 0 (of 800) |
| 30min | 0.0732 | 0.1349 | 0.0538 | 9.10 / 7.73 | 0.981 | 1.000 | 0.47% | 0 / 0 (of 800) |
| 1h | 0.0552 | 0.1786 | 0.0950 | 12.40 / 9.73 | 0.975 | 1.004 | 0.47% | 0 / 0 (of 800) |

## 5. Extra Realism Checks

_Stylized facts computed on `1h` long rollouts (June test); VSTOXX correlations computed on 64 s block rollouts._

### 5.1 Signature Plot (Realised Variance per Second)

| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |
| --- | ---: | ---: | ---: |
| 2s | 0.05735 | 0.06725 | 1.173 |
| 4s | 0.05197 | 0.05899 | 1.135 |
| 10s | 0.04522 | 0.05074 | 1.122 |
| 30s | 0.03938 | 0.04408 | 1.119 |
| 60s | 0.03762 | 0.04179 | 1.111 |
| 120s | 0.03523 | 0.04099 | 1.163 |
| 300s | 0.03332 | 0.04034 | 1.211 |

_Test intervals inside the 0.80–1.25 ratio band: 7/7._

### 5.2 Average Book Shape & Level-1 Queue (Test)

- **Level-1 queue**: KS = `0.0528`, W1 = `11.58` lots; L1 queue p10/p50/p90 real = 52/177/316, gen = 41/163/308 lots

| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 185.8 | 163.9 | 0.882 | 178.0 | 176.8 | 0.993 |
| L2 | 376.5 | 346.5 | 0.920 | 371.2 | 351.4 | 0.947 |
| L3 | 385.7 | 364.9 | 0.946 | 383.3 | 358.8 | 0.936 |
| L4 | 362.6 | 343.9 | 0.948 | 364.4 | 340.1 | 0.933 |
| L5 | 345.1 | 330.8 | 0.958 | 344.0 | 326.8 | 0.950 |
| L6 | 330.7 | 319.5 | 0.966 | 327.7 | 313.8 | 0.957 |
| L7 | 315.0 | 304.3 | 0.966 | 313.2 | 298.5 | 0.953 |
| L8 | 296.6 | 290.1 | 0.978 | 293.2 | 282.3 | 0.963 |
| L9 | 291.2 | 286.9 | 0.985 | 290.9 | 277.6 | 0.954 |
| L10 | 291.6 | 290.4 | 0.996 | 287.3 | 278.1 | 0.968 |

### 5.3 Intraday Seasonality (Test, UTC Buckets)

| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 07:30-09:30 | 0.3487 | 0.3758 | 1.0177 | 1.0337 | 5709.9 | 5784.9 |
| 09:30-11:30 | 0.2898 | 0.3285 | 1.0121 | 1.0304 | 6430.4 | 6144.0 |
| 11:30-13:30 | 0.3316 | 0.3528 | 1.0201 | 1.0356 | 6228.2 | 6188.7 |
| 13:30-15:00 | 0.4163 | 0.4409 | 1.0155 | 1.0457 | 7143.1 | 5948.3 |

### 5.4 VSTOXX Cross-Market Link (64 s Blocks)

| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test (June) | 483 | +0.242 | +0.277 | +0.181 | +0.279 |
