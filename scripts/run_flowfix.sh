#!/usr/bin/env bash
# Train and evaluate all flow fix runs (configs/*_flowfix.yaml), most important first.
# Each run is evaluated right after training. A failed run is logged and the next one starts.
# Old runs and reports are never touched: every run id and report name contains "flowfix".
#
# Usage, from code/:  caffeinate -is bash scripts/run_flowfix.sh
set -uo pipefail

RUNS=../data/generative/lobgan/runs
BL=../data/generative/lobgan/baselines
LOG=../data/generative/lobgan/flowfix_$(date +%Y%m%d_%H%M%S).log
FAILED=()

run() {  # config split seed
  local config=$1 split=$2 seed=$3
  local name res dir
  name=$(basename "$config" .yaml)
  res=$(awk '/^res:/{print $2}' "$config")
  echo "=== $(date '+%a %H:%M') train $name split=$split seed=$seed" | tee -a "$LOG"
  if ! uv run python -m lobgen.lobgan.train --config "$config" --split "$split" --seed "$seed"; then
    FAILED+=("train $name $split s$seed"); return
  fi
  dir=$(ls -d "$RUNS/${name}_split${split}_s${seed}_"* | tail -1)
  echo "=== $(date '+%a %H:%M') eval $dir" | tee -a "$LOG"
  uv run python -m lobgen.lobgan.evaluate --run-dir "$dir" --baselines "$BL/split_${split}_${res}.json" \
    || FAILED+=("eval $name $split s$seed")
}

# 1. Main model, 3 seeds (Split A, 2 s)
for seed in 42 43 44; do run configs/sample6m_2s_markov_cn0p05_flowfix.yaml A "$seed"; done
# 2. Split B walk forward folds
for fold in B0 B1 B2 B3; do run configs/sample6m_2s_markov_cn0p05_flowfix.yaml "$fold" 42; done
# 3. Finer resolutions
run configs/sample6m_1s_markov_cn0p05_flowfix.yaml A 42
run configs/sample6m_0p5s_markov_cn0p05_flowfix.yaml A 42
# 4. Ablations of the main model
run configs/sample6m_2s_markov_flowfix.yaml A 42                # without condition noise
run configs/sample6m_2s_markov_cn0p05_noctx_flowfix.yaml A 42   # without slow context
run configs/sample6m_2s_markov_cn0p05_noflow_flowfix.yaml A 42  # without flow in the condition
run configs/sample6m_2s_cn0p05_flowfix.yaml A 42                # with 64 s GRU history (about 7 h)

uv run python -m lobgen.lobgan.summarize --out reports/summary_flowfix.md
echo "=== $(date '+%a %H:%M') done. Failed: ${#FAILED[@]} ${FAILED[*]:-}" | tee -a "$LOG"
