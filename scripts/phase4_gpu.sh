#!/bin/bash
# Phase 4 on the GPU (~2.5 h): is the CNN's weakness on unfamiliar speech about unknown words or a different recording?
# Noise-trained models with 10 of the 25 non-command words (data.HOLDOUT_WORDS) left out of training, 3 seeds each.
# Then two streams of Speech Commands test clips, same recordings: the words they know, and only the held-out words.
# Resumable: a run whose results/official-<run>.json exists is not retrained.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q

runs=""
for seed in 42 43 44; do
  for arch in gru lstm cnn; do
    run=$arch-official-ho; [ "$seed" != 42 ] && run=$run-s$seed
    runs="$runs $run"
    [ -f results/official-$run.json ] && { echo "skip $run"; continue; }
    $PY -m kws train $arch --device cuda --seed $seed --run $run --holdout
    $PY -m kws eval $run
  done
done
$PY -m kws stream --kind known-ho $runs
$PY -m kws stream --kind unknown-ho $runs
