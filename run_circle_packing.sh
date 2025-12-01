#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="circle_packing"
OUTPUT="breakthrough_paradigms_and_mert"  # New output folder for stagnation monitoring

# API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:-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}"

# === RUN ===
EXAMPLE="${BASE}/examples/${TASK}"
CONFIG="${EXAMPLE}/config_phase_1.yaml"  # Using config_phase_1.yaml

python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

