#!/bin/bash
#
# Run all 5 benchmarks for OpenEvolve v0.1 (with stagnation detection + multi-child, NO paradigms)
#
# Benchmarks: EPLB, Transaction Scheduling, Telemetry Repair, PRISM, LLM-SQL
#
# Usage:
#   ./run_all_benchmarks_v0.1.sh [benchmark]
#
# Examples:
#   ./run_all_benchmarks_v0.1.sh          # Run all benchmarks
#   ./run_all_benchmarks_v0.1.sh eplb     # Run only EPLB
#   ./run_all_benchmarks_v0.1.sh prism    # Run only PRISM
#

set -e

# === SETUP ===
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERSION="v0.1"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# Output base directory - clearly marked with version
OUTPUT_BASE="${SCRIPT_DIR}/experiments_output_${VERSION}"

# API Key - must be set in environment
if [ -z "${OPENAI_API_KEY}" ]; then
    echo "ERROR: OPENAI_API_KEY environment variable is not set"
    echo "Please set it with: export OPENAI_API_KEY='your-key-here'"
    exit 1
fi

# === BENCHMARK DEFINITIONS ===
declare -A BENCHMARKS=(
    ["eplb"]="examples_ADRS/eplb"
    ["txn_scheduling"]="examples_ADRS/txn_scheduling"
    ["telemetry_repair"]="examples_ADRS/telemetry_repair"
    ["prism"]="examples_ADRS/prism"
    ["llm_sql"]="examples_ADRS/llm_sql"
)

# === FUNCTIONS ===
run_benchmark() {
    local name=$1
    local path=$2

    echo ""
    echo "========================================"
    echo "Running benchmark: ${name} (${VERSION})"
    echo "========================================"

    local example_dir="${SCRIPT_DIR}/${path}"
    local config="${example_dir}/config.yaml"
    local output_dir="${OUTPUT_BASE}/${name}_${TIMESTAMP}"

    if [ ! -f "${config}" ]; then
        echo "ERROR: Config file not found: ${config}"
        return 1
    fi

    if [ ! -f "${example_dir}/initial_program.py" ]; then
        echo "ERROR: initial_program.py not found in ${example_dir}"
        return 1
    fi

    if [ ! -f "${example_dir}/evaluator.py" ]; then
        echo "ERROR: evaluator.py not found in ${example_dir}"
        return 1
    fi

    mkdir -p "${output_dir}"

    echo "Config: ${config}"
    echo "Output: ${output_dir}"
    echo ""

    python "${SCRIPT_DIR}/openevolve-run.py" \
        "${example_dir}/initial_program.py" \
        "${example_dir}/evaluator.py" \
        --config "${config}" \
        --output "${output_dir}"

    echo ""
    echo "Completed: ${name}"
    echo "Results saved to: ${output_dir}"
}

# === MAIN ===
echo "=========================================="
echo "OpenEvolve ${VERSION} Benchmark Runner"
echo "=========================================="
echo "Output directory: ${OUTPUT_BASE}"
echo ""

# Check which benchmark(s) to run
if [ -n "$1" ]; then
    # Run specific benchmark
    benchmark="$1"
    if [ -z "${BENCHMARKS[$benchmark]}" ]; then
        echo "ERROR: Unknown benchmark: ${benchmark}"
        echo "Available benchmarks: ${!BENCHMARKS[@]}"
        exit 1
    fi
    run_benchmark "${benchmark}" "${BENCHMARKS[$benchmark]}"
else
    # Run all benchmarks
    echo "Running all 5 benchmarks..."
    for benchmark in eplb txn_scheduling telemetry_repair prism llm_sql; do
        run_benchmark "${benchmark}" "${BENCHMARKS[$benchmark]}"
    done
fi

echo ""
echo "=========================================="
echo "All requested benchmarks completed!"
echo "Results in: ${OUTPUT_BASE}"
echo "=========================================="
