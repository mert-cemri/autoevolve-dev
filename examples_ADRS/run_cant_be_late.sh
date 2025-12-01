#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="cant-be-late"
OUTPUT="breakthrough_paradigms_$(date +%Y%m%d_%H%M%S)"  # Output folder with timestamp

# API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:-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}"

# === RUN ===
EXAMPLE="${BASE}/${TASK}"
CONFIG="${EXAMPLE}/config.yaml"

# Note: cant-be-late uses initial_greedy.py as the initial program
python ${BASE}/../openevolve-run.py \
    ${EXAMPLE}/initial_greedy.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

