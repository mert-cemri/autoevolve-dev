#!/usr/bin/env python3
"""
Visualize learning rate schedules for different examples
"""

import matplotlib.pyplot as plt
from openevolve.lr_scheduler import LearningRateScheduler, LRSchedulerConfig


def plot_schedule(config, total_iterations, title, ax):
    """Plot a single LR schedule"""
    scheduler = LearningRateScheduler(config, total_iterations)

    iterations = list(range(total_iterations))
    lrs = [scheduler.get_lr(i) for i in iterations]

    ax.plot(iterations, lrs, linewidth=2, color='#2E86AB')
    ax.fill_between(iterations, lrs, alpha=0.3, color='#2E86AB')
    ax.set_xlabel('Iteration', fontsize=10)
    ax.set_ylabel('Max Line Changes (M)', fontsize=10)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # Add phase annotations
    if config.scheduler_type == "warmup_cosine":
        ax.axvline(config.warmup_iterations, color='red', linestyle='--',
                   alpha=0.5, label=f'Warmup End (iter {config.warmup_iterations})')
        ax.legend(fontsize=8)


# Create figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Learning Rate Schedules for OpenEvolve Examples',
             fontsize=14, fontweight='bold', y=1.02)

# 1. Signal Processing
signal_config = LRSchedulerConfig(
    scheduler_type="warmup_cosine",
    initial_lr=5,
    min_lr=3,
    max_lr=25,
    warmup_iterations=30,
    cosine_cycles=1.0
)
plot_schedule(signal_config, 100,
              'Signal Processing\n(100 iterations)', axes[0])

# 2. MLX Metal Kernel
mlx_config = LRSchedulerConfig(
    scheduler_type="warmup_cosine",
    initial_lr=3,
    min_lr=2,
    max_lr=15,
    warmup_iterations=8,
    cosine_cycles=1.0
)
plot_schedule(mlx_config, 25,
              'MLX Metal Kernel\n(25 iterations)', axes[1])

# 3. Circle Packing (if using diff-based)
circle_config = LRSchedulerConfig(
    scheduler_type="warmup_cosine",
    initial_lr=10,
    min_lr=2,
    max_lr=40,
    warmup_iterations=20,
    cosine_cycles=1.0
)
plot_schedule(circle_config, 100,
              'Circle Packing*\n(100 iterations, diff-based only)', axes[2])

plt.tight_layout()
plt.savefig('lr_schedules_comparison.png', dpi=150, bbox_inches='tight')
print("Saved visualization to lr_schedules_comparison.png")

# Print schedule details
print("\n" + "="*70)
print("LEARNING RATE SCHEDULE DETAILS")
print("="*70)

configs = [
    ("Signal Processing", signal_config, 100),
    ("MLX Metal Kernel", mlx_config, 25),
    ("Circle Packing", circle_config, 100)
]

for name, config, total in configs:
    scheduler = LearningRateScheduler(config, total)
    print(f"\n{name}:")
    print(f"  Type: {config.scheduler_type}")
    print(f"  Range: {config.min_lr} → {config.max_lr} → {config.min_lr} lines")
    print(f"  Warmup: {config.warmup_iterations} iterations")
    print(f"  Sample schedule:")

    sample_iters = [0, config.warmup_iterations // 2, config.warmup_iterations,
                    total // 2, total - 1]
    for it in sample_iters:
        if it < total:
            lr = scheduler.get_lr(it)
            print(f"    Iteration {it:3d}: M = {lr:2d} line changes allowed")

print("\n" + "="*70)
print("* Circle Packing currently uses full rewrites (diff_based_evolution=false)")
print("  LR scheduler only active when switched to diff-based evolution")
print("="*70)
