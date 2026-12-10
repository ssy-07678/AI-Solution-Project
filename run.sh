#!/usr/bin/env bash
# Run training and held-out evaluation using one shared configuration.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash run.sh [config.json] [all|logistic_regression|decision_tree|random_forest] [all|baseline|tune]'
    echo 'Default: train baseline and tuned models, then evaluate the tuned models.'
    exit 0
fi
if [[ $# -gt 3 ]]; then
    echo 'Too many arguments. Run bash run.sh --help.' >&2
    exit 2
fi
CONFIG=${1:-config.json}
MODEL=${2:-all}
STAGE=${3:-all}
PYTHON=${PYTHON:-python}
case "$MODEL" in all|logistic_regression|decision_tree|random_forest) ;; *) echo "Invalid model: $MODEL" >&2; exit 2 ;; esac
case "$STAGE" in all|baseline|tune) ;; *) echo "Invalid stage: $STAGE" >&2; exit 2 ;; esac
RUN_ID=$("$PYTHON" -c 'from datetime import datetime; print(datetime.now().strftime("%Y%m%d_%H%M%S_%f"))')

if [[ "$STAGE" == all || "$STAGE" == baseline ]]; then
    "$PYTHON" -m src.train --config "$CONFIG" --model "$MODEL" --stage baseline --run-id "$RUN_ID"
fi
if [[ "$STAGE" == all || "$STAGE" == tune ]]; then
    "$PYTHON" -m src.train --config "$CONFIG" --model "$MODEL" --stage tune --run-id "$RUN_ID"
    EVAL_STAGE=tune
else
    EVAL_STAGE=baseline
fi

# Evaluate exactly the models created in this run, rather than whichever files are newest.
"$PYTHON" -m src.evaluate --config "$CONFIG" --model "$MODEL" --stage "$EVAL_STAGE" --run-id "$RUN_ID"