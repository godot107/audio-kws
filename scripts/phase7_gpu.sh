#!/bin/bash
# Phase 7 on the GPU (~1 h, scoring only): does the phase 5 "ignore speech" training hold up on conversation?
# AMI meeting speech (python -m kws fetch-ami) as the negative-only stream for the noise-trained (-noise), LibriSpeech-
# negative (-neg) and frame-by-frame (framegru2) models. Thresholds still come from the known-word stream.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q
runs=""
for seed in 42 43 44; do
  sfx=""; [ "$seed" != 42 ] && sfx=-s$seed
  for arch in gru lstm cnn; do runs="$runs $arch-official-noise$sfx $arch-official-neg$sfx"; done
done
$PY -m kws stream --kind meetings $runs
$PY -m kws framegru stream --kind meetings --runs framegru2-official framegru2-official-s43 framegru2-official-s44
$PY -m kws stream-report
