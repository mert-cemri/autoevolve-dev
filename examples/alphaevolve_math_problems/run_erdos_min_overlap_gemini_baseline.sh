#!/bin/bash
# Baseline run: Original OpenEvolve settings + Gemini model
# Runs 3 times with timestamps for fair comparison

cd "$(dirname "$0")"
export PYTHONPATH="$(cd "$(dirname "$0")/../.." && pwd):$PYTHONPATH"
# Set Gemini API key (or export OPENAI_API_KEY before running)
# export OPENAI_API_KEY="YOUR_GEMINI_API_KEY_HERE"  # Uncomment and set your Gemini API key

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROBLEM_DIR="erdos_min_overlap"

echo "=========================================="
echo "BASELINE: erdos_min_overlap (Gemini)"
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

