#!/bin/bash

# Circle Packing with Learning Rate Scheduler
# NOTE: LR scheduler is INACTIVE by default (uses full rewrites)
# To activate: change diff_based_evolution to true in config_lr_scheduler.yaml

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( cd "${SCRIPT_DIR}/../.." && pwd )"

OUTPUT_DIR="${SCRIPT_DIR}/openevolve_output_lr_scheduler"

echo "=========================================="
echo "Circle Packing - LR Scheduler Experiment"
echo "=========================================="
echo ""
echo "⚠️  NOTE: This example uses diff_based_evolution"
echo "    The default circle packing uses full rewrites."
echo ""
echo "Configuration:"
echo "  - Scheduler: warmup_cosine"
echo "  - Min LR: 2 lines"
echo "  - Max LR: 40 lines (aggressive)"
echo "  - Warmup: 20 iterations"
echo "  - Total: 100 iterations"
echo ""
echo "Schedule:"
echo "  Iter 0-20:   2 → 40 lines (warmup)"
echo "  Iter 20-100: 40 → 2 lines (cosine decay)"
echo ""
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

# Create a diff-based config for LR scheduler demo
cat > "${SCRIPT_DIR}/config_lr_scheduler.yaml" << 'EOF'
# Circle Packing with Diff-Based Evolution and LR Scheduler
# Modified from config_custom.yaml to use diff-based evolution

search_strategy: "map_elites"

max_iterations: 100
checkpoint_interval: 10
log_level: "INFO"
random_seed: 42

llm:
  primary_model: "gpt-5"
  primary_model_weight: 0.8
  secondary_model: "gpt-5-mini"
  secondary_model_weight: 0.2
  temperature: 0.7
  top_p: 0.95
  max_tokens: 8192
  timeout: 300

prompt:
  system_message: |
    You are an expert mathematician specializing in circle packing problems and computational geometry.
    Your task is to improve a constructor function that produces an arrangement of 26 circles in a unit square,
    maximizing the sum of their radii. The AlphaEvolve paper achieved 2.635 for n=26.

    Key geometric insights:
    - Circle packings often follow hexagonal patterns in the densest regions
    - Maximum density for infinite circle packing is pi/(2*sqrt(3)) ≈ 0.9069
    - Edge effects make square container packing harder than infinite packing
    - Circles can be placed in layers or shells when confined to a square
    - Variable radii allow better space utilization than uniform sizes
    - Perfect symmetry may not yield the optimal packing due to edge effects
    - Mathematical optimization (scipy.optimize) can significantly improve initial constructions

    Strategies to explore:
    - Hexagonal/grid-based patterns with strategic positioning
    - Variable-sized circles (larger in center, smaller at edges)
    - Hybrid approaches combining geometric construction with numerical optimization
    - Using scipy.optimize.minimize for fine-tuning positions and radii
    - Strategic placement at corners and edges to maximize space usage

    Focus on designing explicit constructors with optimization steps, not iterative search algorithms.
  num_top_programs: 3
  num_diverse_programs: 2
  use_template_stochasticity: true

database:
  population_size: 60
  archive_size: 25
  num_islands: 4
  feature_dimensions:
    - "sum_radii"
    - "complexity"
  feature_bins:
    sum_radii: 20
    complexity: 10
  elite_selection_ratio: 0.3
  exploration_ratio: 0.3
  exploitation_ratio: 0.4
  migration_interval: 10
  migration_rate: 0.1

evaluator:
  timeout: 600
  cascade_evaluation: true
  cascade_thresholds: [0.5, 0.75]
  parallel_evaluations: 4
  use_llm_feedback: false
  max_retries: 2

# CHANGED: Using diff-based evolution to enable LR scheduler
diff_based_evolution: true
allow_full_rewrites: false
max_code_length: 100000

# Learning Rate Scheduler
lr_scheduler:
  scheduler_type: "warmup_cosine"
  initial_lr: 10
  min_lr: 2
  max_lr: 40
  warmup_iterations: 20
  cosine_cycles: 1.0

early_stopping_patience: 30
early_stopping_metric: "combined_score"
convergence_threshold: 0.01
EOF

echo "Created config_lr_scheduler.yaml with diff-based evolution enabled"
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
echo "Note: This used DIFF-BASED evolution instead of full rewrites"
echo "Compare with standard circle packing (full rewrites) to see difference"
echo ""
echo "Check LR schedule in logs:"
echo "  grep 'max_line_changes' ${OUTPUT_DIR}/logs/*.log"
echo "=========================================="
