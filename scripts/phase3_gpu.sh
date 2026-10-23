#!/bin/bash
# Phase 3 on the GPU (~3.5 h): stream-aware training. Each training clip becomes a 1 s window with the word anywhere
# in it, plus a 36th class "none" (windows with at most a fifth of a word, or only noise). Training noise as in
# phase 2. Three seeds per model, then the clip evaluation and the streaming test (stream.py).
# Resumable: a run whose results/official-<run>.json exists is not retrained.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q
[ -f data/features/official-train-wave.npy ] || $PY -m kws prepare-waves

runs=""
for seed in 42 43 44; do
  for arch in gru lstm cnn; do
    run=$arch-official-stream; [ "$seed" != 42 ] && run=$run-s$seed
    runs="$runs $run"
    [ -f results/official-$run.json ] && { echo "skip $run"; continue; }
    $PY -m kws train $arch --device cuda --seed $seed --run $run --stream
    $PY -m kws eval $run
  done
done
$PY -m kws stream $runs
$PY -m kws stream-report
$PY -m kws report
