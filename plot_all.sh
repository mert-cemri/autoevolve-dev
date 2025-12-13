#!/bin/bash
# Script to run all visualization scripts for a given example folder

# Set the circle packing folder here
FOLDER="examples/circle_packing10"

# Or use command line argument if provided
if [ $# -ge 1 ]; then
    FOLDER="$1"
fi

echo "Running visualizations for: $FOLDER"
echo ""

# Run cell usage visualization
echo "1. Generating cell usage plot..."
python3 visualize_cell_usage.py "$FOLDER"
echo ""

# Run checkpoint analysis (different script for circle_packing vs others)
echo "2. Generating checkpoint analysis plot..."
if [[ "$FOLDER" == *"circle_packing"* ]]; then
    python3 visualize_checkpoints.py "$FOLDER"
else
    python3 visualize_signal_processing.py "$FOLDER"
fi
echo ""

# Run checkpoint retention analysis
echo "3. Generating checkpoint retention plot..."
python3 visualize_checkpoint_retention.py "$FOLDER"
echo ""

echo "All visualizations complete!"
echo "Output saved to: $FOLDER/openevolve_output/logs/"

