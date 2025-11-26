#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="signal_processing"
OUTPUT="adaptive_exploration_stagnation_prompts"

# === RUN ===
EXAMPLE="${BASE}/examples/${TASK}"
CONFIG="${EXAMPLE}/config.yaml"


python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

