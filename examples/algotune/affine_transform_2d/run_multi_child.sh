#!/bin/bash

# Affine Transform 2D (AlgoTune) with Multi-Child Generation
# Tests Phase 1-3: Multiple diverse children per iteration with hybrid summarization

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_multi_child_v2"

echo "=========================================="
echo "Affine Transform 2D - Multi-Child Generation"
echo "=========================================="
echo ""
echo "Task: Optimize 2D affine transformation"
echo "Category: AlgoTune Signal Processing Benchmark"
echo ""
echo "Testing multi-child generation (Phase 1-3):"
echo "  - Exploitation: 1 child (refine best)"
echo "  - Exploration: 3 children (orthogonal approaches)"
echo "  - Summarization: Hybrid static + LLM analysis"
echo "  - Selection: Auto-select ≤3, top-k for >3"
echo ""
echo "Expected diversity in approaches:"
echo "  - JAX JIT compilation"
echo "  - Numba acceleration"
echo "  - Scipy optimizations"
echo "  - Pure NumPy vectorization"
echo "  - Hybrid combinations"
echo ""
echo "Configuration:"
echo "  - Evolution mode: Diff-based"
echo "  - Total: 100 iterations"
echo "  - Expected: ~60 exploitation + ~40 exploration"
echo "  - Children per iteration: 1-3 adaptive"
echo "  - Benchmark: AlgoTune baseline comparison"
echo ""
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/initial_program.py" \
    "${SCRIPT_DIR}/evaluator.py" \
    --config "${SCRIPT_DIR}/config_multi_child.yaml" \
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
echo "Check approach diversity (summaries):"
echo "  grep 'summary:' ${OUTPUT_DIR}/logs/*.log | head -15"
echo ""
echo "View best AlgoTune speedup:"
echo "  cat ${OUTPUT_DIR}/best/best_program_info.json | grep combined_score"
echo ""
echo "Analyze diversity of approaches:"
echo "  grep 'Strategy\\|Dimensions\\|Libraries' ${OUTPUT_DIR}/logs/*.log | head -30"
echo "=========================================="
