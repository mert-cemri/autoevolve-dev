#!/bin/bash

# Online Bin Packing with Multi-Child Generation
# Tests Phase 1-3: Multiple diverse children per iteration with hybrid summarization

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../../.." && pwd )"

# Default to first_fit initial program, but allow override via command line argument
INITIAL_PROGRAM="${1:-first_fit}"
OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_multi_child_${INITIAL_PROGRAM}"

echo "=========================================="
echo "Online Bin Packing - Multi-Child Generation"
echo "=========================================="
echo ""
echo "Task: Optimize online bin packing algorithm"
echo "Category: Online Optimization"
echo "Initial Program: ${INITIAL_PROGRAM}.py"
echo ""
echo "Testing multi-child generation (Phase 1-3):"
echo "  - Exploitation: 1 child (refine best)"
echo "  - Exploration: 3 children (orthogonal approaches)"
echo "  - Summarization: Hybrid static + LLM analysis"
echo "  - Selection: Auto-select ≤3, top-k for >3"
echo ""
echo "Configuration:"
echo "  - Evolution mode: Diff-based"
echo "  - Total: 100 iterations"
echo "  - Expected: ~65 exploitation + ~35 exploration"
echo "  - Children per iteration: 1-3 adaptive"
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
    --config "${SCRIPT_DIR}/config_multi_child_error_retry.yaml" \
    --output "${OUTPUT_DIR}" \
    --iterations 100

echo ""
echo "=========================================="
echo "Evolution complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "Check multi-child generation in logs:"
echo "  grep 'Generating.*children' ${OUTPUT_DIR}/logs/*.log | head -20"
echo ""
echo "Check selection decisions:"
echo "  grep 'selected.*using' ${OUTPUT_DIR}/logs/*.log | head -20"
echo ""
echo "Check approach summaries:"
echo "  grep 'summary:' ${OUTPUT_DIR}/logs/*.log | head -10"
echo ""
echo "View best score:"
echo "  cat ${OUTPUT_DIR}/best/best_program_info.json | grep combined_score"
echo "=========================================="
echo ""
echo "Note: You can run with different initial programs by passing an argument:"
echo "  ./run_multi_child.sh first_fit           # Start from First Fit (default)"
echo "  ./run_multi_child.sh best_fit            # Start from Best Fit"
echo "  ./run_multi_child.sh worst_fit           # Start from Worst Fit"
echo "  ./run_multi_child.sh next_fit            # Start from Next Fit"
echo "  ./run_multi_child.sh almost_worst_fit    # Start from Almost Worst Fit"
echo "  ./run_multi_child.sh refined_first_fit   # Start from Refined First Fit"
echo "  ./run_multi_child.sh harmonic_k          # Start from Harmonic K"
echo "  ./run_multi_child.sh empty               # Start from Empty"
