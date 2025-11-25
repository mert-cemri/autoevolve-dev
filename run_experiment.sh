#!/bin/bash

# === EDIT THESE ===
# TASK="circle_packing"
TASK="prism"
# TASK="algotune/eigenvectors_complex"
# TASK="algotune/fft_convolution"
# TASK="signal_processing"  
CONFIG="config_ablation_mode_aware_prompts.yaml"
OUTPUT="ablation_mode_aware_prompts_gpt5_1_uniform"

# === RUN ===
BASE="$(cd "$(dirname "$0")" && pwd)"
EXAMPLE="${BASE}/examples/${TASK}"

python ${BASE}/openevolve-run.py \
    ${EXAMPLE}/initial_program.py \
    ${EXAMPLE}/evaluator.py \
    --config ${EXAMPLE}/${CONFIG} \
    --output ${EXAMPLE}/${OUTPUT}