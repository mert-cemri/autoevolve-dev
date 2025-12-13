#!/bin/bash
# Baseline run: Original OpenEvolve settings + Gemini model
# Runs 3 times with timestamps for fair comparison

cd "$(dirname "$0")"
# Set Gemini API key (export OPENAI_API_KEY before running, or uncomment below)
if [ -z "$OPENAI_API_KEY" ]; then
    echo "ERROR: OPENAI_API_KEY not set. Please export it before running."
    exit 1
fi
export PYTHONPATH="$(cd "$(dirname "$0")/../.." && pwd):$PYTHONPATH"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROBLEM_DIR="minimizing_max_min_dist/3"

echo "=========================================="
echo "BASELINE: minimizing_max_min_dist/3 (Gemini)"
echo "Original OE settings, 3 runs"
echo "Timestamp: ${TIMESTAMP}"
echo "=========================================="

for i in 1 2 3; do
    OUTPUT="${PROBLEM_DIR}/output_gemini_baseline_run${i}_${TIMESTAMP}"
    echo ""
    echo ">>> Starting run ${i}/3: ${OUTPUT}"
    echo ""
    
    python -m openevolve \
        "${PROBLEM_DIR}/initial_program.py" \
        --config "${PROBLEM_DIR}/config_gemini_baseline.yaml" \
        --output "${OUTPUT}"
    
    echo ""
    echo ">>> Completed run ${i}/3"
    echo ""
done

echo "=========================================="
echo "All 3 runs completed!"
echo "=========================================="

