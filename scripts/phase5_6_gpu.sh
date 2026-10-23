#!/bin/bash
# Phases 5 and 6 on the GPU (~5 h). Needs LibriSpeech train-clean-100 (python -m kws fetch-librispeech --train).
# Phase 5: noise-trained models plus a "none" class learned from 1 s pieces of LibriSpeech train-clean-100 sentences
#          without commands (different speakers from the dev/test-clean unfamiliar-speech test). 3 seeds each.
# Phase 6: the frame-by-frame streaming GRU (framewise.py), same noise and negatives, 3 seeds.
# Both then get the known-word and the unfamiliar-speech streams. Resumable.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q
[ -f data/features/libri-neg-wave.npy ] || $PY -m kws prepare-negatives

runs=""
for seed in 42 43 44; do
  for arch in gru lstm cnn; do
    run=$arch-official-neg; [ "$seed" != 42 ] && run=$run-s$seed
    runs="$runs $run"
    [ -f results/official-$run.json ] && { echo "skip $run"; continue; }
    $PY -m kws train $arch --device cuda --seed $seed --run $run --negatives
    $PY -m kws eval $run
  done
done
$PY -m kws stream $runs
$PY -m kws stream --oov $runs

fruns=""
for seed in 42 43 44; do
  run=framegru-official; [ "$seed" != 42 ] && run=$run-s$seed
  fruns="$fruns $run"
  [ -f models/$run/model.safetensors ] && { echo "skip $run"; continue; }
  $PY -m kws framegru train --run $run --seed $seed --device cuda
done
$PY -m kws framegru stream --runs $fruns --kind words
$PY -m kws framegru stream --runs $fruns --kind oov
$PY -m kws stream-report

# Re-score runs evaluated before two evaluate.py fixes (2026-10-23): macro F1 over held-out words, and per-word
# recall dropping clips answered "none".
for run in gru-official-ho gru-official-stream lstm-official-stream cnn-official-stream \
           gru-official-stream-s43 lstm-official-stream-s43 cnn-official-stream-s43 \
           gru-official-stream-s44 lstm-official-stream-s44 cnn-official-stream-s44; do
  $PY -m kws eval $run
done
$PY -m kws stream-report
$PY -m kws report
