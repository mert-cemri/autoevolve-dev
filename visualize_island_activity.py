#!/usr/bin/env python3
"""
Visualize MAP-Elites cell activity across islands from OpenEvolve log files.

This script parses log files to extract MAP-Elites cell activity (occupations and improvements)
and creates heatmaps showing activity levels for each island.

Usage:
    python visualize_island_activity.py <example_folder>
    python visualize_island_activity.py examples/circle_packing3
"""

import re
import sys
import yaml
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def parse_log_file(log_path):
    """
    Parse OpenEvolve log file to extract MAP-Elites cell activity.
    
    Returns:
        dict: {island_id: {(complexity, diversity): count}}
    """
    activity = defaultdict(lambda: defaultdict(int))
    
    # Patterns to match:
    # "New MAP-Elites cell occupied in island 0: {'complexity': 2, 'diversity': 0}"
    # "Island 0 MAP-Elites cell improved: {'complexity': 2, 'diversity': 0} (fitness: 0.364 -> 0.586)"
    
    pattern_new = re.compile(
        r'New MAP-Elites cell occupied in island (\d+): \{\'complexity\': (\d+), \'diversity\': (\d+)\}'
    )
    pattern_improved = re.compile(
        r'Island (\d+) MAP-Elites cell improved: \{\'complexity\': (\d+), \'diversity\': (\d+)\}'
    )
    
    with open(log_path, 'r') as f:
        for line in f:
            # Check for new cell occupation
            match = pattern_new.search(line)
            if match:
                island = int(match.group(1))
                complexity = int(match.group(2))
                diversity = int(match.group(3))
                activity[island][(complexity, diversity)] += 1
            
            # Check for cell improvement
            match = pattern_improved.search(line)
            if match:
                island = int(match.group(1))
                complexity = int(match.group(2))
                diversity = int(match.group(3))
                activity[island][(complexity, diversity)] += 1
    
    return activity

def create_heatmap(activity_data, island_id, num_bins, output_path=None):
    """
    Create a heatmap for a single island showing cell activity.
    
    Args:
        activity_data: dict of {(complexity, diversity): count}
        island_id: Island number
        num_bins: Number of bins per feature (grid size)
        output_path: Optional path to save the figure
    """
    # Initialize grid
    grid = np.zeros((num_bins, num_bins), dtype=int)
    
    # Fill grid with activity counts
    for (complexity, diversity), count in activity_data.items():
        if 0 <= complexity < num_bins and 0 <= diversity < num_bins:
            grid[diversity, complexity] = count  # Note: diversity is rows, complexity is columns
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Create heatmap
    sns.heatmap(
        grid,
        annot=True,
        fmt='d',
        cmap='YlOrRd',
        cbar_kws={'label': 'Activity Count'},
        ax=ax,
        linewidths=0.5,
        linecolor='gray'
    )
    
    # Labels and title
    ax.set_xlabel('Complexity Bin', fontsize=12)
    ax.set_ylabel('Diversity Bin', fontsize=12)
    ax.set_title(f'Island {island_id} - MAP-Elites Cell Activity\n(Total: {int(grid.sum())} events)', 
                 fontsize=14, fontweight='bold')
    
    # Invert y-axis so bin 0 is at top
    ax.invert_yaxis()
    
    # Set ticks
    ax.set_xticks(np.arange(num_bins) + 0.5)
    ax.set_yticks(np.arange(num_bins) + 0.5)
    ax.set_xticklabels(range(num_bins))
    ax.set_yticklabels(range(num_bins))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved heatmap for Island {island_id} to {output_path}")
    
    return fig

def find_latest_log_file(example_dir):
    """Find the most recent log file in the example directory."""
    log_dir = example_dir / "openevolve_output" / "logs"
    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory not found: {log_dir}")
    
    log_files = list(log_dir.glob("openevolve_*.log"))
    if not log_files:
        raise FileNotFoundError(f"No log files found in {log_dir}")
    
    # Sort by modification time, most recent first
    log_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return log_files[0]

def find_config_file(example_dir):
    """Find the config YAML file in the example directory."""
    # Try common config file names
    config_names = ["config_phase_1.yaml", "config.yaml", "config.yml"]
    
    for name in config_names:
        config_path = example_dir / name
        if config_path.exists():
            return config_path
    
    raise FileNotFoundError(f"No config file found in {example_dir}. Tried: {config_names}")

def load_config(config_path):
    """Load configuration from YAML file and extract relevant parameters."""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Extract database config
    db_config = config_dict.get('database', {})
    
    # Get feature_bins (default: 10)
    feature_bins = db_config.get('feature_bins', 10)
    if isinstance(feature_bins, dict):
        # If it's a dict, use the first value or average
        feature_bins = list(feature_bins.values())[0] if feature_bins else 10
    
    # Get num_islands (default: 5)
    num_islands = db_config.get('num_islands', 5)
    
    return {
        'feature_bins': int(feature_bins),
        'num_islands': int(num_islands),
        'config_path': config_path
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize_island_activity.py <example_folder> [output_dir]")
        print("Example: python visualize_island_activity.py examples/circle_packing3")
        sys.exit(1)
    
    # Get example folder path
    example_dir = Path(sys.argv[1])
    if not example_dir.exists():
        print(f"Error: Example folder not found: {example_dir}")
        sys.exit(1)
    
    # Find config file
    try:
        config_path = find_config_file(example_dir)
        print(f"Found config file: {config_path}")
        config = load_config(config_path)
        num_bins = config['feature_bins']
        num_islands = config['num_islands']
        print(f"Loaded config: feature_bins={num_bins}, num_islands={num_islands}")
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("Using defaults: feature_bins=10, num_islands=5")
        num_bins = 10
        num_islands = 5
    
    # Find latest log file
    try:
        log_path = find_latest_log_file(example_dir)
        print(f"Found latest log file: {log_path}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Output directory
    if len(sys.argv) > 2:
        output_dir = Path(sys.argv[2])
    else:
        output_dir = log_path.parent / "island_heatmaps"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nParsing log file: {log_path}")
    print(f"Feature bins: {num_bins}x{num_bins}")
    print(f"Number of islands: {num_islands}")
    print(f"Output directory: {output_dir}\n")
    
    # Parse log file
    activity = parse_log_file(log_path)
    
    if not activity:
        print("Warning: No MAP-Elites activity found in log file!")
        return
    
    # Find all islands
    islands = sorted(activity.keys())
    print(f"\nFound activity in {len(islands)} island(s): {islands}")
    
    # Create heatmap for each island
    figures = []
    for island_id in islands:
        island_activity = activity[island_id]
        total_events = sum(island_activity.values())
        print(f"  Island {island_id}: {total_events} total events, {len(island_activity)} unique cells")
        
        output_path = output_dir / f"island_{island_id}_activity.png"
        fig = create_heatmap(island_activity, island_id, num_bins, output_path)
        figures.append(fig)
    
    # Also create a combined figure with all islands
    if len(islands) > 1:
        # Calculate grid size for subplots
        n_cols = min(4, len(islands))
        n_rows = (len(islands) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
        
        # Handle axes array - convert to flat list
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.flatten() if hasattr(axes, 'flatten') else list(axes)
        else:
        axes = axes.flatten()
        
        for idx, island_id in enumerate(islands):
            if idx >= len(axes):
                break
            
            island_activity = activity[island_id]
            grid = np.zeros((num_bins, num_bins), dtype=int)
            
            for (complexity, diversity), count in island_activity.items():
                if 0 <= complexity < num_bins and 0 <= diversity < num_bins:
                    grid[diversity, complexity] = count
            
            sns.heatmap(
                grid,
                annot=True,
                fmt='d',
                cmap='YlOrRd',
                cbar_kws={'label': 'Activity Count'},
                ax=axes[idx],
                linewidths=0.5,
                linecolor='gray'
            )
            
            axes[idx].set_xlabel('Complexity Bin', fontsize=10)
            axes[idx].set_ylabel('Diversity Bin', fontsize=10)
            axes[idx].set_title(f'Island {island_id} (Total: {int(grid.sum())})', 
                               fontsize=12, fontweight='bold')
            axes[idx].invert_yaxis()
            axes[idx].set_xticks(np.arange(num_bins) + 0.5)
            axes[idx].set_yticks(np.arange(num_bins) + 0.5)
            axes[idx].set_xticklabels(range(num_bins))
            axes[idx].set_yticklabels(range(num_bins))
        
        # Hide unused subplots
        for idx in range(len(islands), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('MAP-Elites Cell Activity Across All Islands', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        combined_path = output_dir / "all_islands_activity.png"
        plt.savefig(combined_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved combined heatmap to {combined_path}")
    
    print(f"\n✅ Visualization complete! Check {output_dir} for heatmap images.")
    
    # Show plots (optional, comment out if running headless)
    # plt.show()

if __name__ == "__main__":
    main()

