#!/usr/bin/env python3
"""Visualize program retention between checkpoints."""

import sys
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(sys.argv[1] if len(sys.argv) > 1 else input("Folder: ").strip())

# Find checkpoints directory
checkpoints_dir = folder / "openevolve_output" / "checkpoints"

if not checkpoints_dir.exists():
    print(f"Error: Checkpoints directory not found: {checkpoints_dir}")
    exit(1)

# Find all checkpoint directories and sort by number
checkpoint_dirs = sorted(
    checkpoints_dir.glob("checkpoint_*"),
    key=lambda p: int(re.search(r'checkpoint_(\d+)', p.name).group(1)) if re.search(r'checkpoint_(\d+)', p.name) else 0
)

if len(checkpoint_dirs) < 2:
    print(f"Error: Need at least 2 checkpoints, found {len(checkpoint_dirs)}")
    exit(1)

# Load metadata from all checkpoints
checkpoint_data = []

for checkpoint_dir in checkpoint_dirs:
    metadata_file = checkpoint_dir / "metadata.json"
    
    if not metadata_file.exists():
        print(f"Warning: {metadata_file} not found, skipping")
        continue
    
    try:
        with open(metadata_file) as f:
            metadata = json.load(f)
        
        # Extract programs from island_feature_maps
        # island_feature_maps is a list of dicts, one per island
        # Each dict maps feature keys to program IDs
        island_feature_maps = metadata.get("island_feature_maps", [])
        
        # Get all program IDs from all islands
        all_programs = set()
        for island_map in island_feature_maps:
            if isinstance(island_map, dict):
                all_programs.update(island_map.values())
        
        checkpoint_num = int(re.search(r'checkpoint_(\d+)', checkpoint_dir.name).group(1))
        
        checkpoint_data.append({
            "checkpoint": checkpoint_num,
            "programs": all_programs,
            "num_programs": len(all_programs)
        })
        
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"Warning: Error reading {metadata_file}: {e}")
        continue

if len(checkpoint_data) < 2:
    print(f"Error: Need at least 2 valid checkpoints, found {len(checkpoint_data)}")
    exit(1)

# Calculate retention percentages
retention_data = []

# First checkpoint has no previous to compare against
retention_data.append({
    "checkpoint": checkpoint_data[0]["checkpoint"],
    "retention_pct": 100.0,  # 100% retention (all programs are "new")
    "num_programs": checkpoint_data[0]["num_programs"],
    "retained": checkpoint_data[0]["num_programs"],
    "new": 0
})

# Compare each checkpoint with the previous one
for i in range(1, len(checkpoint_data)):
    current = checkpoint_data[i]
    previous = checkpoint_data[i-1]
    
    current_programs = current["programs"]
    previous_programs = previous["programs"]
    
    # Find programs that were in previous checkpoint
    retained_programs = current_programs.intersection(previous_programs)
    num_retained = len(retained_programs)
    num_new = len(current_programs - previous_programs)
    num_removed = len(previous_programs - current_programs)
    total_current = len(current_programs)
    net_change = num_new - num_removed  # Net change in population size
    
    # Calculate retention percentage
    if total_current > 0:
        retention_pct = (num_retained / total_current) * 100.0
    else:
        retention_pct = 0.0
    
    retention_data.append({
        "checkpoint": current["checkpoint"],
        "retention_pct": retention_pct,
        "num_programs": total_current,
        "retained": num_retained,
        "new": num_new,
        "removed": num_removed,
        "net_change": net_change
    })

# Extract data for plotting
checkpoints = [d["checkpoint"] for d in retention_data]
retention_pcts = [d["retention_pct"] for d in retention_data]
num_programs = [d["num_programs"] for d in retention_data]
retained_counts = [d["retained"] for d in retention_data]
new_counts = [d["new"] for d in retention_data]
removed_counts = [d.get("removed", 0) for d in retention_data]
net_changes = [d.get("net_change", 0) for d in retention_data]

# Create plot
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Font sizes
label_fontsize = 14
title_fontsize = 16
tick_fontsize = 12
legend_fontsize = 12

# Plot 1: Retention percentage over checkpoints
axes[0].plot(checkpoints, retention_pcts, 'o-', linewidth=2, markersize=6, color='blue', label='Retention %')
axes[0].set_xlabel('Checkpoint', fontsize=label_fontsize)
axes[0].set_ylabel('Retention Percentage (%)', fontsize=label_fontsize)
axes[0].set_title('Program Retention Between Checkpoints\n(% of programs from previous checkpoint)', fontsize=title_fontsize)
axes[0].tick_params(axis='both', labelsize=tick_fontsize)
axes[0].legend(fontsize=legend_fontsize)
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0, 105])  # 0-105% to show full range

# Plot 2: Number of programs (retained vs new vs removed vs net change)
axes[1].plot(checkpoints, num_programs, 'o-', linewidth=2, markersize=6, color='black', label='Total Programs')
axes[1].plot(checkpoints, retained_counts, 's-', linewidth=2, markersize=6, color='green', label='Retained from Previous')
axes[1].plot(checkpoints, new_counts, '^-', linewidth=2, markersize=6, color='red', label='New Programs (appeared)')
axes[1].plot(checkpoints, removed_counts, 'v-', linewidth=2, markersize=6, color='orange', label='Removed Programs')
axes[1].plot(checkpoints, net_changes, 'x-', linewidth=1.5, markersize=5, color='purple', label='Net Change (new - removed)', alpha=0.7)
axes[1].set_xlabel('Checkpoint', fontsize=label_fontsize)
axes[1].set_ylabel('Number of Programs', fontsize=label_fontsize)
axes[1].set_title('Program Counts: Total, Retained, New, Removed, and Net Change\n(Note: New programs can exceed iterations due to replacements)', fontsize=title_fontsize)
axes[1].tick_params(axis='both', labelsize=tick_fontsize)
axes[1].legend(fontsize=legend_fontsize)
axes[1].grid(True, alpha=0.3)
axes[1].axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)

plt.tight_layout()
output_path = folder / "openevolve_output" / "logs" / "checkpoint_retention.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=150)
print(f"Saved to {output_path}")
print(f"Processed {len(checkpoint_data)} checkpoints")

# Print summary statistics
print("\nSummary:")
print(f"Average retention: {sum(retention_pcts[1:]) / len(retention_pcts[1:]):.1f}%")
print(f"Min retention: {min(retention_pcts[1:]):.1f}%")
print(f"Max retention: {max(retention_pcts[1:]):.1f}%")
print(f"\nNote: 'New Programs' counts all programs that appear in current checkpoint")
print(f"but weren't in previous checkpoint. This can exceed the number of iterations")
print(f"because programs can be replaced in cells (old removed, new added).")
print(f"Net Change = New - Removed shows the actual population size change.")

