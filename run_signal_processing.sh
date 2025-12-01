#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="signal_processing"
OUTPUT="breakthrough_paradigms_and_mert"

# === RUN ===
EXAMPLE="${BASE}/examples/${TASK}"
CONFIG="${EXAMPLE}/config.yaml"

export OPENAI_API_KEY="${OPENAI_API_KEY:?ERROR: OPENAI_API_KEY not set}"

python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

