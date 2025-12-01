#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="cant-be-late-multi"
OUTPUT="breakthrough_paradigms_$(date +%Y%m%d_%H%M%S)"  # Output folder with timestamp

# API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:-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}"

# === RUN ===
EXAMPLE="${BASE}/${TASK}"
CONFIG="${EXAMPLE}/config.yaml"

python ${BASE}/../openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

