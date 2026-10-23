#!/bin/bash
# Phase 6b on the GPU (~2.5 h): the frame-by-frame GRU v2, trained on 6 s sequences of 3 items (words, LibriSpeech
# pieces, silence) so it hears words follow one another. v1 (2 s, one word) drifted on a continuous stream.
# 3 seeds, then the known-word and the unfamiliar-speech streams with no state resets. Resumable.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q
fruns=""
for seed in 42 43 44; do
  run=framegru2-official; [ "$seed" != 42 ] && run=$run-s$seed
  fruns="$fruns $run"
  [ -f models/$run/model.safetensors ] && { echo "skip $run"; continue; }
  $PY -m kws framegru train --run $run --seed $seed --device cuda
done
$PY -m kws framegru stream --runs $fruns --kind words
$PY -m kws framegru stream --runs $fruns --kind oov
$PY -m kws stream-report
