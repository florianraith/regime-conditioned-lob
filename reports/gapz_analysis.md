# Analysis: `gapz` Runs vs Main Model (`sample6m_2s_markov_cn0p05_flowfix`) and k-NN

**Verdict: Keep `sample6m_2s_markov_cn0p05_flowfix` as the main model. Do not replace it with `sample6m_2s_cn0p05_flowfix_gapz`.**

`gapz` cuts the 64 s invalid-book rate almost in half (`31.3% → 17.8%` in June, `43.1% → 33.7%` in April), which confirms that scaling near-constant gaps by their dequantised std helps projection rates. However, because `gapz` also re-enables the 64 s GRU history encoder (`use_history: true`), it regresses on almost every realism, forecast, long-horizon, and stress metric, runs `5.4×` slower per rollout block, takes `4.2×` longer to train, and degrades severely past 40k steps.

---

## 1. Confirmed Differences (Configs, `transform.json`, `summary.json`, `metrics.jsonl`)

| Setting | Main (`markov_cn0p05_flowfix`) | `gapz` (`cn0p05_flowfix_gapz`) | Control (`cn0p05_flowfix`, s42 only) |
| --- | --- | --- | --- |
| Seeds (Split A, 2 s) | `s42`, `s43`, `s44` | `s42`, `s43`, `s44` | `s42` |
| `use_history` (64 s GRU) | `false` (Markov) | `true` (GRU 128) | `true` (GRU 128) |
| `max_steps` (actual run) | `100,000` | `200,000` | `100,000` |
| `best_step` selected | `20k`, `62k`, `98k` | `40k`, `10k`, `12k` | `24k` |
| Train wall time / seed | `~2.5 h` (`~9,130 s`) | `~10.6 h` (`~38,100 s`) | `~6.0 h` (`21,491 s`) |
| Rollout speed (`ms / 64 s block`) | `0.23 ms` | `1.27 ms` (`5.4×` slower) | `0.71 ms` |
| Gap scaling (`transform.json`) | `GAP_STD_FLOOR=0.05` (`spread=0.1368`, deeper gaps clamped to `1.0`) | `GAP_DEQUANT_VAR=1/12` (`spread=0.3194`, deeper gaps `0.2887`) | `GAP_STD_FLOOR=0.05` (`0.1368`, `1.0`) |
| Evaluation protocol (`eval_config`) | `500 × 8` (64 s), `200 × 4 = 800` (long), `n_valid ≈ 470` | `2000 × 20` (64 s), `500 × 8 = 4000` (long), `n_valid ≈ 1900` | `500 × 8` (64 s), `200 × 4 = 800` (long) |

- **Note on training trajectory (`metrics.jsonl`)**: All three `gapz` seeds peaked early (`10k–40k` steps) and degraded strongly across the second half of the 200k-step run (val score at 200k: `0.539`, `0.255`, `0.564` vs best `0.081`, `0.129`, `0.169`). By contrast, `main` stayed near `0.09–0.12` through 100k steps.
- **Note on evaluation sample size**: `gapz` used the expanded evaluation defaults from commit `055ef06` (`4000` long paths vs `800` for `main`), so collapse counts are reported as **rates (%)** and VSTOXX correlations are paired with each run's own matched real reference.

---

## 2. June Test (Split A, 2 s) — Mean ± Std Over 3 Seeds

### 2.1 Headline One-Step, 64 s Block, Forecast, and 1 h Stability Metrics

| Metric | k-NN (`k=50`) | Main Markov (3 seeds) | `gapz` GRU (3 seeds) | GRU no-`gapz` (s42) | Better (Main vs `gapz`) |
| --- | ---: | ---: | ---: | ---: | --- |
| Val checkpoint score | `0.1201` | **`0.1011 ± 0.0168`** | `0.1768 ± 0.0429` | `0.0893` | Main |
| 1-step `dm` KS | `0.0108` | `0.0116 ± 0.0004` | **`0.0106 ± 0.0035`** | `0.0071` | Tie / `gapz` |
| 1-step `spread` KS | `0.0048` | **`0.0104 ± 0.0014`** | `0.0150 ± 0.0059` | `0.0092` | Main |
| 1-step `n_trd` KS | `0.0133` | **`0.0814 ± 0.0035`** | `0.0936 ± 0.0039` | `0.0999` | Main |
| 1-step `dv_ask_1` KS | `0.1928` | **`0.0712 ± 0.0070`** | `0.0830 ± 0.0177` | `0.0778` | Main |
| `P(dm=0)` (real `0.877`) | `0.885` | **`0.868 ± 0.002`** | `0.866 ± 0.006` | `0.870` | Tie |
| `dv` adj corr (real `-0.301`) | `+0.252` | **`-0.299 ± 0.003`** | `-0.287 ± 0.011` | `-0.296` | Main |
| 64 s Price KS | `0.0247` | **`0.0259 ± 0.0037`** | `0.0333 ± 0.0070` | `0.0341` | Main |
| 64 s Price W1 | `0.0645` | **`0.0651 ± 0.0034`** | `0.0835 ± 0.0093` | `0.0779` | Main |
| 64 s Volume KS | `0.0815` | **`0.0417 ± 0.0118`** | `0.0561 ± 0.0103` | `0.0437` | Main |
| 64 s Volume W1 (lots) | `12.30` | **`6.19 ± 0.90`** | `8.72 ± 1.19` | `6.14` | Main |
| 64 s Return KS | `0.0483` | **`0.0437 ± 0.0136`** | `0.0563 ± 0.0105` | `0.0653` | Main |
| 64 s `\|r\|` ACF MAE | `0.0229` | **`0.0101 ± 0.0017`** | `0.0142 ± 0.0112` | `0.0116` | Main |
| CRPS 2 s / 10 s / 60 s | `0.096 / 0.342 / 0.691` | **`0.093 / 0.330 / 0.707`** | `0.094 / 0.330 / 0.717` | `0.095 / 0.337 / 0.716` | Main |
| Cov80 60 s (target `0.800`) | `0.910` | **`0.887 ± 0.008`** | `0.915 ± 0.005` | `0.870` | Main |
| 64 s Rollout Proj % | `0.00%` | `1.09% ± 0.82%` | **`0.77% ± 0.22%`** | `1.88%` | **`gapz`** |
| 64 s Rollout Invalid % | `0.0%` | `31.3% ± 21.3%` | **`17.8% ± 3.0%`** | `51.5%` | **`gapz`** |
| 1 h Final-64s Price KS | - | **`0.0287 ± 0.0025`** | `0.1932 ± 0.1371` | `0.1319` | Main (`6.7×` better) |
| 1 h Final-64s Vol KS | - | **`0.2660 ± 0.2872`** | `0.4812 ± 0.1519` | `0.4700` | Main |
| 1 h Return KS | - | **`0.0704 ± 0.0366`** | `0.4703 ± 0.1785` | `0.3925` | Main (`6.7×` better) |
| 1 h Return Std (Gen/Real) | - | **`2.21 ± 1.38`** | `4.09 ± 3.35` (`s42: 7.85`) | `6.07` | Main |
| 1 h Spread Drift (End/Start) | - | **`1.000 ± 0.009`** | `1.237 ± 0.326` (`s42: 1.61`) | `1.051` | Main |
| 1 h Collapse Rate (%) | - | **`0.00% ± 0.00%`** | `10.49% ± 15.89%` (`s42: 28.8%`) | `0.00%` | Main |

### 2.2 Section 5 Extra Realism Checks (June Test)

| Check | Main Markov (3 seeds) | `gapz` GRU (3 seeds) | GRU no-`gapz` (s42) |
| --- | ---: | ---: | ---: |
| Signature ratio `2s / 10s / 60s / 300s` (target `0.80–1.25`) | **`1.43 / 1.59 / 1.95 / 2.88`** | `8.15 / 10.24 / 13.73 / 18.46` (`s42: 44.4×` at 300 s) | `4.75 / 6.20 / 11.01 / 20.79` |
| Book shape L1 queue KS | **`0.093 ± 0.085`** | `0.297 ± 0.096` | `0.275` |
| Book shape L1 queue W1 (lots) | **`24.1 ± 26.0`** | `74.1 ± 18.4` | `61.3` |
| Mean L1–10 depth ratio (Gen/Real) | `1.115 ± 0.195` | `0.955 ± 0.372` (`[0.67, 1.37, 0.82]`) | `0.791` |
| Intraday vol RMS ratio (`07:30..15:00`) | **`1.10–1.30×`** | `1.97–2.88×` | `1.80–2.46×` |
| VSTOXX vs 64 s RV Spearman (Gen vs Real) | `+0.260 ± 0.023` (real `+0.139`) | `+0.396 ± 0.010` (real `+0.195`) | `+0.325` (real `+0.139`) |
| VSTOXX vs 64 s Spread Spearman (Gen vs Real) | `+0.280 ± 0.073` (real `+0.226`) | `+0.212 ± 0.042` (real `+0.151`) | `+0.154` (real `+0.226`) |

---

## 3. April Stress Test (2025-03-31 to 2025-04-17, 2 s) — Mean ± Std Over 3 Seeds

*(k-NN baselines are only precomputed on June test in `split_A_2s.json`; April compares the GAN variants directly.)*

### 3.1 Headline One-Step, 64 s Block, Forecast, and 30 min Stability Metrics

| Metric | Main Markov (3 seeds) | `gapz` GRU (3 seeds) | GRU no-`gapz` (s42) | Better (Main vs `gapz`) |
| --- | ---: | ---: | ---: | --- |
| 1-step `dm` KS | **`0.0225 ± 0.0146`** | `0.0273 ± 0.0050` | `0.0273` | Main |
| 1-step `spread` KS | **`0.0138 ± 0.0038`** | `0.0176 ± 0.0055` | `0.0077` | Main |
| `P(dm=0)` (real `0.609`) | `0.628 ± 0.007` | **`0.599 ± 0.025`** | `0.619` | Tie (tighter on Main) |
| 64 s Price KS | **`0.0545 ± 0.0076`** | `0.0546 ± 0.0345` (`s42: 0.092`) | `0.0639` | Main (4.5× lower seed std) |
| 64 s Price W1 | **`0.2765 ± 0.0424`** | `0.4822 ± 0.4714` (`s42: 1.020`) | `0.3873` | Main |
| 64 s Volume KS | **`0.0924 ± 0.0035`** | `0.1644 ± 0.0355` | `0.1224` | Main |
| 64 s Volume W1 (lots) | **`12.73 ± 1.78`** | `22.65 ± 6.22` | `13.92` | Main |
| 64 s `\|r\|` ACF MAE | **`0.0341 ± 0.0238`** | `0.0811 ± 0.0346` | `0.0116` | Main |
| CRPS 60 s | **`2.138 ± 0.019`** | `2.236 ± 0.199` | `2.092` | Main |
| Cov80 60 s (target `0.800`) | **`0.800 ± 0.013`** | `0.847 ± 0.021` | `0.830` | Main |
| 64 s Rollout Proj % | **`2.10% ± 1.34%`** | `2.51% ± 1.51%` | `2.32%` | Main |
| 64 s Rollout Invalid % | `43.1% ± 17.3%` | **`33.7% ± 3.5%`** | `54.8%` | **`gapz`** |
| 30 min Final-64s Price KS | **`0.0640 ± 0.0107`** | `0.1688 ± 0.1677` (`s42: 0.362`) | `0.0478` | Main |
| 30 min Final-64s Vol KS | **`0.3664 ± 0.1422`** | `0.5429 ± 0.2447` | `0.4088` | Main |
| 30 min Return Std (Gen/Real) | **`1.28 ± 0.42`** | `1.79 ± 1.50` (`[3.46, 0.56, 1.35]`) | `0.64` | Main |
| 30 min Spread Drift | **`1.017 ± 0.055`** | `1.207 ± 0.360` (`s42: 1.62`) | `0.994` | Main |
| 30 min Collapse Rate (%) | `19.29% ± 17.13%` (`[0.9, 34.8, 22.3]%`) | `16.28% ± 26.17%` (`[46.5, 0.0, 2.4]%`) | `0.00%` | High variance in both |

### 3.2 Section 5 Extra Realism Checks (April Stress)

| Check | Main Markov (3 seeds) | `gapz` GRU (3 seeds) | GRU no-`gapz` (s42) |
| --- | ---: | ---: | ---: |
| Signature ratio `2s / 10s / 60s / 300s` (target `0.80–1.25`) | **`1.18 / 1.07 / 1.01 / 1.20`** (7/7 in band) | `2.51 / 2.54 / 2.65 / 3.28` (`[0.27×..8.44×]`) | `0.53 / 0.44 / 0.42 / 0.44` |
| Book shape L1 queue KS | **`0.240 ± 0.029`** | `0.303 ± 0.164` | `0.215` |
| Book shape L1 queue W1 (lots) | **`32.7 ± 23.4`** | `57.1 ± 55.5` | `33.9` |
| Intraday vol RMS ratio (`07:30..15:00`) | **`0.92–1.34×`** | `1.12–1.54×` (std `0.79–1.08`) | `0.54–0.91×` |
| VSTOXX vs 64 s RV Spearman (Gen vs Real) | **`+0.738 ± 0.039`** (real `+0.668`) | `+0.853 ± 0.038` (real `+0.664`) | `+0.748` (real `+0.668`) |
| VSTOXX vs 64 s Spread Spearman (Gen vs Real) | **`+0.484 ± 0.240`** (real `+0.400`) | `+0.630 ± 0.238` (real `+0.389`) | `+0.631` (real `+0.400`) |

---

## 4. Separating `use_history: true` (GRU) from `GAP_DEQUANT_VAR` (`gapz`)

Comparing `gapz` against the 1-seed GRU control (`sample6m_2s_cn0p05_flowfix_splitA_s42`) isolates the two changes:

1. **The GRU history encoder causes the long-horizon blow-up / drift**, not `gapz`: even without `gapz`, `gru_nogapz` already produces `6.07×` 1 h return std, `0.393` 1 h return KS, `20.8×` 300 s signature ratio, and `0.275` L1 queue KS in June. Feedback through the recurrent hidden state amplifies small rollout errors far faster than the Markov generator.
2. **`GAP_DEQUANT_VAR = 1/12` cleanly fixes book-projection invalidity**: on the GRU it drops 64 s invalid-book rate from `51.5% → 17.8%` (June) and `54.8% → 33.7%` (April), and lowers spread/gap projection noise. However, it does not cure the GRU's instability and worsens checkpoint selection (`val_score 0.089 → 0.177`, early collapse on `s42`).

---

## 5. Recommendation & Next Steps

- **Keep `sample6m_2s_markov_cn0p05_flowfix` as the main 2 s model.** It beats `gapz` on June and April across 64 s realism, long-horizon drift, signature plot, book shape, VSTOXX calibration, seed stability, and speed, while beating k-NN on volume realism (`0.042` vs `0.082`), `dv` adjacent correlation (`-0.299` vs `+0.252`), `|r|` ACF (`0.010` vs `0.023`), and Cov80 (`0.887` vs `0.910`).
- **No need to re-run `discriminator_test.py` or change `MAIN_CONFIG_BY_RES` for `gapz`.**
- **Optional clean ablation (only if lower invalid-book rate is desired before market impact / GAN-R):** test `GAP_DEQUANT_VAR` **without** the GRU (`use_history: false`, `100k` steps — i.e., `sample6m_2s_markov_cn0p05_flowfix_gapz`), since `transforms.py` already uses `GAP_DEQUANT_VAR` on `HEAD`.
