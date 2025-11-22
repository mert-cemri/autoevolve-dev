#!/bin/bash

# Cache Eviction - Vanilla OpenEvolve
# Baseline experiment without multi-child generation or advanced features

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../../.." && pwd )"

# Default to LRU initial program, but allow override via command line argument
INITIAL_PROGRAM="${1:-lru}"
OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_vanilla_${INITIAL_PROGRAM}"

echo "=========================================="
echo "Cache Eviction - Vanilla OpenEvolve"
echo "=========================================="
echo ""
echo "Task: Optimize cache eviction algorithm"
echo "Category: System Caching Optimization"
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
    echo "Available programs: clock, empty, fifo, lfu, lru"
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
echo "  ./run_vanilla.sh lru   # Start from LRU (default)"
echo "  ./run_vanilla.sh lfu   # Start from LFU"
echo "  ./run_vanilla.sh fifo  # Start from FIFO"
echo "  ./run_vanilla.sh clock # Start from Clock"
echo "  ./run_vanilla.sh empty # Start from Empty"
