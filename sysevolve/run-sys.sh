#!/bin/bash

# Parse command line arguments
REMOVE_CACHE=false
while [[ $# -gt 0 ]]; do
    case $1 in
        -rc|--remove-cache)
            REMOVE_CACHE=true
            shift
            ;;
        *)
            echo "Unknown option $1"
            echo "Usage: $0 [-rc|--remove-cache]"
            echo "  -rc, --remove-cache    Remove scheduling/sysevolve_output folder before running"
            exit 1
            ;;
    esac
done

# # Resolve repository root (parent of this script directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$SCRIPT_DIR"

# Remove scheduling/sysevolve_output folder if -rc flag is provided
if [ "$REMOVE_CACHE" = true ]; then
    echo "Removing txn-scheduling/sysevolve_output folder..."
    rm -rf benchmarks/txn-scheduling/sysevolve_output
    echo "Cache cleared."
fi

python sysevolve-run.py \
    benchmarks/txn-scheduling/initial_program.py \
    benchmarks/txn-scheduling/evaluator.py \
    --config benchmarks/txn-scheduling/config_openai.yaml \
    --iterations 25 \
    --output benchmarks/txn-scheduling/sysevolve_output 
    # --checkpoint benchmarks/txn-scheduling/sysevolve_output/checkpoints/checkpoint_25 \
    # --log-level DEBUG
    # --output openevolve_output \
    

echo ""
echo "Evolution complete! Check benchmarks/txn-scheduling/sysevolve_output/best/ for the best evolved strategy."