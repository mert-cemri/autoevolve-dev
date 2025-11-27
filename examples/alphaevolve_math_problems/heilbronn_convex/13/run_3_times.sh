#!/bin/bash
# Run heilbronn_convex/13 example 3 times with separate output directories
# Each run records the config and command used

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Configuration
CONFIG_FILE="config.yaml"
INITIAL_PROGRAM="initial_program.py"
EVALUATOR="evaluator.py"
OPENEVOLVE_RUN="../../../../openevolve-run.py"  # Path to openevolve-run.py from heilbronn_convex/13 directory

# Convert to absolute paths for reliability
CONFIG_FILE_ABS="$SCRIPT_DIR/$CONFIG_FILE"
INITIAL_PROGRAM_ABS="$SCRIPT_DIR/$INITIAL_PROGRAM"
EVALUATOR_ABS="$SCRIPT_DIR/$EVALUATOR"

# Resolve relative path properly for openevolve-run.py
# Use cd to resolve the .. components in the path
OPENEVOLVE_RUN_ABS="$(cd "$SCRIPT_DIR" && cd "$(dirname "$OPENEVOLVE_RUN")" && pwd)/$(basename "$OPENEVOLVE_RUN")"

# Check if openevolve-run.py exists
if [ ! -f "$OPENEVOLVE_RUN_ABS" ]; then
    echo "Error: openevolve-run.py not found"
    echo "  Looked for: $OPENEVOLVE_RUN_ABS"
    echo "  Relative path: $OPENEVOLVE_RUN"
    echo "  From directory: $SCRIPT_DIR"
    echo "Please ensure you're running from the heilbronn_convex/13 directory"
    exit 1
fi

# Check if required files exist
if [ ! -f "$CONFIG_FILE_ABS" ]; then
    echo "Error: $CONFIG_FILE not found in $SCRIPT_DIR"
    exit 1
fi

if [ ! -f "$INITIAL_PROGRAM_ABS" ]; then
    echo "Error: $INITIAL_PROGRAM not found in $SCRIPT_DIR"
    exit 1
fi

if [ ! -f "$EVALUATOR_ABS" ]; then
    echo "Error: $EVALUATOR not found in $SCRIPT_DIR"
    exit 1
fi

# Track success/failure
SUCCESS_COUNT=0
FAIL_COUNT=0

# Function to run a single evolution
run_evolution() {
    local run_num=$1
    local output_dir="run_openevolve_gpt_5_${run_num}"
    
    echo "=========================================="
    echo "Starting Run ${run_num}"
    echo "=========================================="
    echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    
    # Create output directory
    mkdir -p "$output_dir"
    
    # Copy config file to output directory for record
    cp "$CONFIG_FILE_ABS" "$output_dir/config_used.yaml"
    echo "✓ Copied config to $output_dir/config_used.yaml"
    
    # Build the command (use relative paths from script directory)
    local cmd="python $OPENEVOLVE_RUN $INITIAL_PROGRAM $EVALUATOR --config $CONFIG_FILE --output $output_dir/openevolve_output"
    
    # Save the exact command to a file with timestamp
    {
        echo "# Command executed for Run ${run_num}"
        echo "# Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "# Working directory: $SCRIPT_DIR"
        echo ""
        echo "$cmd"
    } > "$output_dir/command_used.txt"
    echo "✓ Saved command to $output_dir/command_used.txt"
    
    echo ""
    echo "Running command:"
    echo "$cmd"
    echo ""
    
    # Run the evolution (don't exit on error, just track it)
    eval "$cmd"
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        echo ""
        echo "✓ Run ${run_num} completed successfully"
        ((SUCCESS_COUNT++))
    else
        echo ""
        echo "✗ Run ${run_num} failed with exit code $exit_code"
        ((FAIL_COUNT++))
        # Save error info
        echo "Exit code: $exit_code" >> "$output_dir/command_used.txt"
        echo "Status: FAILED" >> "$output_dir/command_used.txt"
    fi
    
    echo ""
}

# Run 3 times
for i in 2 3; do
    run_evolution $i
done

echo "=========================================="
echo "All 3 runs completed!"
echo "=========================================="
echo ""
echo "Summary:"
echo "  Successful runs: $SUCCESS_COUNT"
echo "  Failed runs: $FAIL_COUNT"
echo ""
echo "Output directories:"
echo "  - run_openevolve_gpt_5_1/"
echo "  - run_openevolve_gpt_5_2/"
echo "  - run_openevolve_gpt_5_3/"
echo ""
echo "Each directory contains:"
echo "  - config_used.yaml (copy of config used)"
echo "  - command_used.txt (exact command executed with timestamp)"
echo "  - openevolve_output/ (evolution results)"
echo ""
if [ $FAIL_COUNT -gt 0 ]; then
    echo "⚠️  Warning: Some runs failed. Check the output directories for details."
    exit 1
else
    echo "✅ All runs completed successfully!"
    exit 0
fi

