#!/bin/bash

# MLX Metal Kernel Optimization with Learning Rate Scheduler
# Conservative warmup-cosine: 2 → 15 → 2 line changes over 25 iterations

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_lr_scheduler"

echo "=========================================="
echo "MLX Metal Kernel - LR Scheduler Experiment"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  - Scheduler: warmup_cosine"
echo "  - Min LR: 2 lines (conservative for Metal)"
echo "  - Max LR: 15 lines"
echo "  - Warmup: 8 iterations"
echo "  - Total: 25 iterations"
echo ""
echo "Schedule:"
echo "  Iter 0-8:  2 → 15 lines (warmup)"
echo "  Iter 8-25: 15 → 2 lines (cosine decay)"
echo ""
echo "Rationale:"
echo "  Metal kernels are fragile - start very conservative"
echo "  to avoid breaking compilation, then explore optimizations"
echo ""
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

cd "${REPO_ROOT}"
python openevolve-run.py \
    "${SCRIPT_DIR}/initial_program.py" \
    "${SCRIPT_DIR}/evaluator.py" \
    --config "${SCRIPT_DIR}/config.yaml" \
    --output "${OUTPUT_DIR}" \
    --iterations 25

echo ""
echo "=========================================="
echo "Evolution complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "Check Metal kernel performance:"
echo "  Best kernel: ${OUTPUT_DIR}/best_program.py"
echo ""
echo "Check LR schedule in logs:"
echo "  grep 'max_line_changes' ${OUTPUT_DIR}/logs/*.log"
echo "=========================================="
