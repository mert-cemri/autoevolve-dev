#!/bin/bash
# Helper script to run all Gemini experiments (vanilla vs autoev)
# Usage: ./run_gemini_experiments.sh <example_name> <variant>
# Example: ./run_gemini_experiments.sh signal_processing vanilla
#          ./run_gemini_experiments.sh signal_processing autoev
#          ./run_gemini_experiments.sh algotune/affine_transform_2d vanilla

# bash run_gemini_experiments.sh algotune/fft_convolution autoev 42
# bash run_gemini_experiments.sh algotune/lu_factorization autoev 42
# bash run_gemini_experiments.sh algotune/polynomial_real autoev 42
# bash run_gemini_experiments.sh algotune/psd_cone_projection autoev 42

# export GEMINI_API_KEY="AIzaSyBQCrWwM6CxALzzHmVsjKOK0MlE12Yir3Y";conda activate autoevolve; cd finalauto/autoevolve 
set -e

EXAMPLE=$1
VARIANT=$2  # vanilla or autoev
SEED=$3

if [ "$SEED" != "42" ] && [ "$SEED" != "43" ] && [ "$SEED" != "44" ]; then
    echo "Error: seed must be 42, 43, or 44"
    exit 1
fi

if [ -z "$EXAMPLE" ] || [ -z "$VARIANT" ] || [ -z "$SEED" ]; then
    echo "Usage: $0 <example_name> <variant> <seed>"
    echo ""
    echo "Example names:"
    echo "  Main examples:"
    echo "    - circle_packing"
    echo "    - mlx_metal_kernel_opt"
    echo "    - signal_processing"
    echo ""
    echo "  AlgoTune examples:"
    echo "    - algotune/affine_transform_2d"
    echo "    - algotune/convolve2d_full_fill"
    echo "    - algotune/eigenvectors_complex"
    echo "    - algotune/fft_cmplx_scipy_fftpack"
    echo "    - algotune/fft_convolution"
    echo "    - algotune/lu_factorization"
    echo "    - algotune/polynomial_real"
    echo "    - algotune/psd_cone_projection"
    echo ""
    echo "Variants: vanilla, autoev"
    echo "Seeds: 42, 43, 44"
    exit 1
fi

if [ "$VARIANT" != "vanilla" ] && [ "$VARIANT" != "autoev" ]; then
    echo "Error: variant must be 'vanilla' or 'autoev'"
    exit 1
fi

EXAMPLE_DIR="examples/${EXAMPLE}"
CONFIG_FILE="${EXAMPLE_DIR}/config_${VARIANT}_gemini.yaml"
OUTPUT_DIR="${EXAMPLE_DIR}/openevolve_output_${VARIANT}_gemini_seed${SEED}"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

# Find initial_program.py and evaluator.py
INITIAL_PROGRAM="${EXAMPLE_DIR}/initial_program.py"
EVALUATOR="${EXAMPLE_DIR}/evaluator.py"

if [ ! -f "$INITIAL_PROGRAM" ]; then
    echo "Error: Initial program not found: $INITIAL_PROGRAM"
    exit 1
fi

if [ ! -f "$EVALUATOR" ]; then
    echo "Error: Evaluator not found: $EVALUATOR"
    exit 1
fi

echo "=========================================="
echo "Running OpenEvolve Experiment"
echo "=========================================="
echo "Example: ${EXAMPLE}"
echo "Variant: ${VARIANT}"
echo "Config: ${CONFIG_FILE}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

python openevolve-run.py \
    "${INITIAL_PROGRAM}" \
    "${EVALUATOR}" \
    --config "${CONFIG_FILE}" \
    --output "${OUTPUT_DIR}" \
    --iterations 100

echo ""
echo "=========================================="
echo "Experiment Complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "View best score:"
echo "  cat ${OUTPUT_DIR}/best/best_program_info.json | grep combined_score"
echo "=========================================="
