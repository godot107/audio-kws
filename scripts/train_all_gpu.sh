#!/bin/bash
# Phase 1 on the GPU (GTX 1660): three models on the speaker-disjoint split, two on the leaky split,
# the AST reference on the full test set, then the report tables. ~2 h.
# Full 30-epoch one-cycle schedule, best epoch kept (patience 0 is the default). --device cuda stops
# instead of silently training on CPU. Curves go to MLflow (mlflow.db, gitignored).
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
$PY -m pytest -q

for arch in gru lstm cnn; do
  $PY -m kws train $arch --device cuda
  $PY -m kws eval $arch-official
done

for arch in gru cnn; do                      # the contrast: same voices in train and test
  $PY -m kws train $arch --split leaky --device cuda
  $PY -m kws eval $arch-leaky --no-ablations
done

$PY -m kws ast
$PY -m kws report
$PY -m kws report --split leaky
