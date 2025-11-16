#!/bin/bash

# Signal Processing with Learning Rate Scheduler
# Conservative Warmup-Cosine schedule: 3 → 10 → 2 line changes over 100 iterations
# (Reduced from 3 → 25 → 3 after analysis showed max_lr=25 was too aggressive)

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_lr_scheduler_tuned1"

echo "=========================================="
echo "Signal Processing - LR Scheduler Experiment"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  - Scheduler: warmup_cosine (CONSERVATIVE)"
echo "  - Min LR: 2 lines"
echo "  - Max LR: 10 lines (was 25 - reduced after analysis)"
echo "  - Warmup: 15 iterations"
echo "  - Total: 100 iterations"
echo ""
echo "Schedule:"
echo "  Iter 0-15:   3 → 10 lines (warmup)"
echo "  Iter 15-100: 10 → 2 lines (cosine decay)"
echo ""
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/initial_program.py" \
    "${SCRIPT_DIR}/evaluator.py" \
    --config "${SCRIPT_DIR}/config_custom.yaml" \
    --output "${OUTPUT_DIR}" \
    --iterations 100

echo ""
echo "=========================================="
echo "Evolution complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "Check logs for LR schedule:"
echo "  grep 'max_line_changes' ${OUTPUT_DIR}/logs/*.log"
echo "=========================================="
