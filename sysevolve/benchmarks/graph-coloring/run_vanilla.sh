#!/bin/bash

# Graph Coloring - Vanilla OpenEvolve
# Baseline experiment without multi-child generation or advanced features

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_vanilla"

echo "=========================================="
echo "Graph Coloring - Vanilla OpenEvolve"
echo "=========================================="
echo ""
echo "Task: Optimize graph coloring algorithm"
echo "Category: Combinatorial Optimization"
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

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/initial_program.py" \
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
