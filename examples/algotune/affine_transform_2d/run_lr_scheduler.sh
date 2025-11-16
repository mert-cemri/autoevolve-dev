#!/bin/bash

# 2D Affine Transform (AlgoTune) with Learning Rate Scheduler
# Warmup-cosine schedule: 2 → 20 → 2 line changes over 150 iterations

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_lr_scheduler"

echo "=========================================="
echo "Affine Transform 2D - LR Scheduler Experiment"
echo "=========================================="
echo ""
echo "Task: Optimize 2D affine transformation"
echo "Category: Signal Processing / Image Transform"
echo ""
echo "Configuration:"
echo "  - Scheduler: warmup_cosine"
echo "  - Min LR: 2 lines"
echo "  - Max LR: 20 lines"
echo "  - Warmup: 30 iterations"
echo "  - Total: 100 iterations"
echo ""
echo "Schedule:"
echo "  Iter 0-30:   2 → 20 lines (warmup)"
echo "  Iter 30-100: 20 → 2 lines (cosine decay)"
echo ""
echo "Rationale:"
echo "  Numerical algorithms need careful optimization"
echo "  Start conservative to maintain accuracy"
echo "  Explore vectorization and optimization techniques at peak"
echo "  Fine-tune with small changes"
echo ""
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/initial_program.py" \
    "${SCRIPT_DIR}/evaluator.py" \
    --config "${SCRIPT_DIR}/config_lr_scheduler.yaml" \
    --output "${OUTPUT_DIR}" \
    --iterations 100

echo ""
echo "=========================================="
echo "Evolution complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "Best program: ${OUTPUT_DIR}/best_program.py"
echo ""
echo "Check LR schedule in logs:"
echo "  grep 'max_line_changes' ${OUTPUT_DIR}/logs/*.log | head -20"
echo ""
echo "View best score:"
echo "  cat ${OUTPUT_DIR}/best_program_info.json | grep combined_score"
echo "=========================================="
