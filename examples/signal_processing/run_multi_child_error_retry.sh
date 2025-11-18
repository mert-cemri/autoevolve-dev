#!/bin/bash

# Signal Processing with Multi-Child Generation
# Tests Phase 1-3: Multiple diverse children per iteration with hybrid summarization
# - Generation and evaluation error retry (2 retries = 3 total attempts each)

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_multi_child_retry"

echo "=========================================="
echo "Signal Processing - Multi-Child Generation"
echo "=========================================="
echo ""
echo "Task: Optimize adaptive filtering algorithm"
echo "Category: Real-time Signal Processing"
echo ""
echo "Testing multi-child generation (Phase 1-3):"
echo "  - Exploitation: 1 child (refine best)"
echo "  - Exploration: 3 children (orthogonal approaches)"
echo "  - Summarization: Hybrid static + LLM analysis"
echo "  - Selection: Auto-select ≤3, top-k for >3"
echo ""
echo "Error retry mechanism:"
echo "  - Generation retries: LLM failures, invalid diffs, no code found, code too long (2 retries = 3 attempts)"
echo "  - Evaluation retries: Syntax errors, import errors, runtime errors (2 retries = 3 attempts)"
echo "  - Retry context: Clear error messages appended to prompt"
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

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/initial_program.py" \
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
echo "Check error retry attempts:"
echo "  grep 'Generation attempt' ${OUTPUT_DIR}/logs/*.log | head -20"
echo ""
echo "Check retry success rate:"
echo "  grep 'RETRY ATTEMPT' ${OUTPUT_DIR}/logs/*.log | wc -l"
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

