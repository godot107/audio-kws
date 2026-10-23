#!/bin/bash
# Phase 2 on the GPU (~5-6 h): noise-augmented training + 3 seeds per model.
#   noise: mix 3 of the 6 background recordings into training (data.TRAIN_NOISES); the sweep on the other 3
#          (data.HELDOUT_NOISES) is the honest robustness test.
#   seeds: 42 (phase 1's runs, reused), 43, 44, for both clean and noise training, so differences between
#          models can be compared with run-to-run noise.
# Resumable: a run whose results/official-<run>.json exists is skipped.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q
[ -f data/features/official-train-wave.npy ] || $PY -m kws prepare-waves

one() {  # one <arch> <seed> <clean|noise>
  local arch=$1 seed=$2 kind=$3 run flags=""
  run=$arch-official; [ "$kind" = noise ] && run=$run-noise && flags=--noise
  [ "$seed" != 42 ] && run=$run-s$seed
  [ -f results/official-$run.json ] && { echo "skip $run"; return; }
  $PY -m kws train $arch --device cuda --seed $seed --run $run $flags
  $PY -m kws eval $run
}

for arch in gru lstm cnn; do one $arch 42 noise; done       # the main question first
for seed in 43 44; do for arch in gru lstm cnn; do one $arch $seed clean; done; done
for seed in 43 44; do for arch in gru lstm cnn; do one $arch $seed noise; done; done
$PY -m kws report
