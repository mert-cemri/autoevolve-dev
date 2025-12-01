#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")/../.." && pwd)"

# === EDIT THESE ===
TASK="alphaevolve_math_problems/circle_packing_rect"
OUTPUT="breakthrough_paradigms"  # Output folder for stagnation monitoring

# API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:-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}"

# === RUN ===
EXAMPLE="${BASE}/examples/${TASK}"
CONFIG="${EXAMPLE}/config.yaml"

python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

