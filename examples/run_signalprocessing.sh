#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="signal_processing"
OUTPUT="breakthrough_paradigms_v01_$(date +%Y%m%d_%H%M%S)"  # Output folder with timestamp

# API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:?ERROR: OPENAI_API_KEY not set}"

# === RUN ===
EXAMPLE="${BASE}/${TASK}"
CONFIG="${EXAMPLE}/config_v01.yaml"

python ${BASE}/../openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

