#!/usr/bin/env python3
"""Visualize combined_score from checkpoint data for signal processing tasks."""

import sys
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1] if len(sys.argv) > 1 else input("Folder: ").strip())

# Find checkpoints directory
checkpoints_dir = folder / "openevolve_output" / "checkpoints"

if not checkpoints_dir.exists():
    print(f"Error: Checkpoints directory not found: {checkpoints_dir}")
    exit(1)

# Collect data from all checkpoints
data = []

# Find all checkpoint directories
checkpoint_dirs = sorted(
    checkpoints_dir.glob("checkpoint_*"),
    key=lambda p: int(re.search(r'checkpoint_(\d+)', p.name).group(1)) if re.search(r'checkpoint_(\d+)', p.name) else 0
)

for checkpoint_dir in checkpoint_dirs:
    best_program_file = checkpoint_dir / "best_program_info.json"
    
    if not best_program_file.exists():
        continue
    
    try:
        with open(best_program_file) as f:
            info = json.load(f)
        
        # Extract data
        best_iteration = info.get("iteration", 0)
        current_iteration = info.get("current_iteration", 0)
        metrics = info.get("metrics", {})
        combined_score = metrics.get("combined_score", 0.0)
        
        data.append({
            "best_iteration": best_iteration,
            "current_iteration": current_iteration,
            "combined_score": combined_score
        })
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Warning: Error reading {best_program_file}: {e}")
        continue

if not data:
    print(f"Error: No valid checkpoint data found in {checkpoints_dir}")
    exit(1)

# Sort by current_iteration
data.sort(key=lambda x: x["current_iteration"])

# Extract arrays for plotting
current_iterations = [d["current_iteration"] for d in data]
best_iterations = [d["best_iteration"] for d in data]
combined_scores = [d["combined_score"] for d in data]

# Create two plots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Font sizes
label_fontsize = 14
title_fontsize = 16
tick_fontsize = 12
legend_fontsize = 12

# Plot 1: Best iteration vs Total iterations
axes[0].plot(current_iterations, best_iterations, 'o-', linewidth=2, markersize=6, label='Best Iteration')
axes[0].plot(current_iterations, current_iterations, '--', linewidth=1, alpha=0.5, label='Total Iterations (diagonal)')
axes[0].set_xlabel('Total Iterations', fontsize=label_fontsize)
axes[0].set_ylabel('Best Iteration', fontsize=label_fontsize)
axes[0].set_title('Best Iteration vs Total Iterations', fontsize=title_fontsize)
axes[0].tick_params(axis='both', labelsize=tick_fontsize)
axes[0].legend(fontsize=legend_fontsize)
axes[0].grid(True, alpha=0.3)

# Plot 2: Combined Score vs Total iterations
axes[1].plot(current_iterations, combined_scores, 'o-', color='blue', linewidth=2, markersize=6, label='Combined Score')
axes[1].set_xlabel('Total Iterations', fontsize=label_fontsize)
axes[1].set_ylabel('Combined Score', fontsize=label_fontsize, color='blue')
axes[1].tick_params(axis='y', labelcolor='blue', labelsize=tick_fontsize)
axes[1].ticklabel_format(style='plain', axis='y', useOffset=False)  # Disable scientific notation
axes[1].set_title('Combined Score vs Total Iterations', fontsize=title_fontsize)
axes[1].tick_params(axis='x', labelsize=tick_fontsize)
axes[1].legend(fontsize=legend_fontsize)
axes[1].grid(True, alpha=0.3)

# Add best score annotation
if combined_scores:
    best_idx = np.argmax(combined_scores)
    best_iteration = current_iterations[best_idx]
    best_score = combined_scores[best_idx]
    axes[1].annotate(
        f'Best: {best_score:.4f} at iteration {best_iteration}',
        xy=(best_iteration, best_score),
        xytext=(10, 10),
        textcoords='offset points',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
        fontsize=legend_fontsize
    )

plt.tight_layout()
output_path = folder / "openevolve_output" / "logs" / "checkpoint_analysis.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=150)
print(f"Saved to {output_path}")
print(f"Processed {len(data)} checkpoints")

