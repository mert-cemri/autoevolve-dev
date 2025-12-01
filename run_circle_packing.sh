#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="circle_packing"
OUTPUT="breakthrough_paradigms_and_mert"  # New output folder for stagnation monitoring

# API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:?ERROR: OPENAI_API_KEY not set}"

# === RUN ===
EXAMPLE="${BASE}/examples/${TASK}"
CONFIG="${EXAMPLE}/config_phase_1.yaml"  # Using config_phase_1.yaml

python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

