#!/bin/bash

# === SETUP ===
BASE="$(cd "$(dirname "$0")" && pwd)"

# === EDIT THESE ===
TASK="llm_sql"
OUTPUT="breakthrough_paradigms"

# === RUN ===
EXAMPLE="${BASE}/examples/${TASK}"
CONFIG="${EXAMPLE}/config.yaml"

export OPENAI_API_KEY="${OPENAI_API_KEY:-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}"

python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}

