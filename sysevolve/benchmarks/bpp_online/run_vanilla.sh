#!/bin/bash

# Online Bin Packing - Vanilla OpenEvolve
# Baseline experiment without multi-child generation or advanced features

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../../.." && pwd )"

# Default to first_fit initial program, but allow override via command line argument
INITIAL_PROGRAM="${1:-first_fit}"
OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_vanilla_${INITIAL_PROGRAM}"

echo "=========================================="
echo "Online Bin Packing - Vanilla OpenEvolve"
echo "=========================================="
echo ""
echo "Task: Optimize online bin packing algorithm"
echo "Category: Online Optimization"
echo "Initial Program: ${INITIAL_PROGRAM}.py"
echo ""
echo "Configuration:"
echo "  - Mode: Vanilla OpenEvolve (baseline)"
echo "  - Evolution mode: Diff-based"
echo "  - Population size: 80"
echo "  - Number of islands: 4"
echo "  - Total iterations: 100"
echo "  - LLM ensemble: gpt-5-mini (0.8) + gpt-5-nano (0.2)"
echo ""
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

# Check if initial program exists
if [ ! -f "${SCRIPT_DIR}/init_programs/${INITIAL_PROGRAM}.py" ]; then
    echo "Error: Initial program '${INITIAL_PROGRAM}.py' not found in init_programs/"
    echo "Available programs: almost_worst_fit, best_fit, empty, first_fit, harmonic_k, next_fit, refined_first_fit, worst_fit"
    exit 1
fi

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/init_programs/${INITIAL_PROGRAM}.py" \
    "${SCRIPT_DIR}/evaluator.py" \
    --config "${SCRIPT_DIR}/config_vanilla.yaml" \
    --output "${OUTPUT_DIR}" \
    --iterations 100

echo ""
echo "=========================================="
echo "Evolution complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "View best score:"
echo "  cat ${OUTPUT_DIR}/best/best_program_info.json | grep combined_score"
echo ""
echo "View checkpoints:"
echo "  ls -la ${OUTPUT_DIR}/checkpoints/"
echo "=========================================="
echo ""
echo "Note: You can run with different initial programs by passing an argument:"
echo "  ./run_vanilla.sh first_fit           # Start from First Fit (default)"
echo "  ./run_vanilla.sh best_fit            # Start from Best Fit"
echo "  ./run_vanilla.sh worst_fit           # Start from Worst Fit"
echo "  ./run_vanilla.sh next_fit            # Start from Next Fit"
echo "  ./run_vanilla.sh almost_worst_fit    # Start from Almost Worst Fit"
echo "  ./run_vanilla.sh refined_first_fit   # Start from Refined First Fit"
echo "  ./run_vanilla.sh harmonic_k          # Start from Harmonic K"
echo "  ./run_vanilla.sh empty               # Start from Empty"
