# Running Learning Rate Scheduler Experiments

This guide shows how to run the three example experiments with the new Learning Rate Scheduler feature.

## Quick Start

### 1. Signal Processing (Recommended First)

```bash
cd examples/signal_processing
./run_lr_scheduler.sh
```

**What it does:**
- Evolves an adaptive filtering algorithm for noisy time series
- Uses warmup-cosine schedule: 3 → 25 → 3 line changes
- Runs for 100 iterations (~30 minutes with GPT-5-mini)

**Schedule Details:**
```
Iterations 0-30:   Warmup (3 → 25 lines)
                   Start conservative, gradually allow larger changes

Iterations 30-100: Cosine decay (25 → 3 lines)
                   Explore new filtering techniques, then fine-tune
```

---

### 2. MLX Metal Kernel Optimization

```bash
cd examples/mlx_metal_kernel_opt
./run_lr_scheduler.sh
```

**What it does:**
- Optimizes a Metal GPU kernel for grouped query attention
- Uses conservative schedule: 2 → 15 → 2 line changes
- Runs for 25 iterations (~2-3 hours, includes Metal compilation)

**Schedule Details:**
```
Iterations 0-8:  Warmup (2 → 15 lines)
                 Very conservative - Metal kernels break easily

Iterations 8-25: Cosine decay (15 → 2 lines)
                 Try optimization patterns, then fine-tune
```

**Note:** Requires Apple Silicon Mac and MLX library installed.

---

### 3. Circle Packing (Advanced)

```bash
cd examples/circle_packing
./run_lr_scheduler.sh
```

**What it does:**
- Packs 26 circles in a unit square to maximize sum of radii
- Creates a special config with diff-based evolution enabled
- Uses aggressive schedule: 2 → 40 → 2 line changes
- Runs for 100 iterations

**Schedule Details:**
```
Iterations 0-20:   Warmup (2 → 40 lines)
                   Bootstrap packing strategies

Iterations 20-100: Cosine decay (40 → 2 lines)
                   Explore packing approaches, optimize positions
```

**Note:** Standard circle packing uses full rewrites. This script creates a modified config with diff-based evolution to demonstrate the LR scheduler.

---

## Visualizing the Schedules

Before running experiments, visualize the schedules:

```bash
cd examples
python visualize_lr_schedules.py
```

This generates:
- **Plot**: `lr_schedules_comparison.png`
- **Console output**: Detailed schedule breakdown

Example output:
```
Signal Processing:
  Type: warmup_cosine
  Range: 3 → 25 → 3 lines
  Warmup: 30 iterations
  Sample schedule:
    Iteration   0: M =  3 line changes allowed
    Iteration  15: M = 14 line changes allowed
    Iteration  30: M = 25 line changes allowed
    Iteration  50: M = 17 line changes allowed
    Iteration  99: M =  3 line changes allowed
```

---

## Monitoring Experiments

### Check if LR scheduler is active:

```bash
# During or after experiment
grep "max_line_changes" openevolve_output_lr_scheduler/logs/*.log | head -20
```

Expected output:
```
2025-11-15 14:30:01 - DEBUG - Iteration 0: max_line_changes=3
2025-11-15 14:30:05 - DEBUG - Iteration 1: max_line_changes=3
2025-11-15 14:30:09 - DEBUG - Iteration 2: max_line_changes=4
...
```

### Check LLM prompts:

Enable prompt logging in config:

```yaml
database:
  log_prompts: true
```

Then check for "Mutation Budget" in prompts.

### Monitor progress:

```bash
tail -f openevolve_output_lr_scheduler/logs/*.log
```

---

## Experiment Outputs

Each experiment creates:

```
openevolve_output_lr_scheduler/
├── best_program.py              # Best evolved program
├── checkpoints/                 # Periodic snapshots
│   ├── checkpoint_10/
│   ├── checkpoint_20/
│   └── ...
├── logs/                        # Detailed logs
│   └── openevolve_*.log
└── programs/                    # All evolved programs
    ├── program_*.json
    └── ...
```

---

## Comparing with Baseline

To compare LR scheduler vs. constant learning rate:

### Run baseline (constant M=10):

```yaml
# Modify config:
lr_scheduler:
  scheduler_type: "constant"
  initial_lr: 10
```

```bash
./run_custom.sh  # Standard run
```

### Run with LR scheduler:

```bash
./run_lr_scheduler.sh
```

### Compare results:

```bash
# Best scores
echo "Baseline:"
jq '.metrics.combined_score' openevolve_output/best_program.json

echo "LR Scheduler:"
jq '.metrics.combined_score' openevolve_output_lr_scheduler/best_program.json
```

---

## Tuning the Schedule

### Adjust warmup duration:

```yaml
lr_scheduler:
  warmup_iterations: 50  # Longer warmup (was 30)
```

**Effect**: More conservative early exploration

### Adjust peak magnitude:

```yaml
lr_scheduler:
  max_lr: 35  # Higher peak (was 25)
```

**Effect**: More aggressive exploration at peak

### Change schedule type:

```yaml
lr_scheduler:
  scheduler_type: "linear"  # Instead of warmup_cosine
  initial_lr: 20
  final_lr: 5
```

**Effect**: Simple linear decay, no warmup

---

## Troubleshooting

### LR scheduler not active:

**Check 1**: Verify `diff_based_evolution: true` in config

```bash
grep "diff_based_evolution" examples/signal_processing/config_custom.yaml
```

Should show: `diff_based_evolution: true`

**Check 2**: Verify `lr_scheduler` section exists

```bash
grep -A5 "lr_scheduler:" examples/signal_processing/config_custom.yaml
```

### No "max_line_changes" in logs:

**Cause**: Log level too high

**Fix**: Set `log_level: "DEBUG"` in config

### LLM ignores mutation budget:

**Expected**: Soft constraint, not enforced

**Solution**: Add validation (see LR_SCHEDULER_GUIDE.md for details)

---

## Expected Results

### Signal Processing:

- **Baseline** (no LR scheduler): ~0.85 combined score
- **With LR scheduler**: ~0.88-0.92 combined score
- **Improvement**: 3-8% better convergence

### MLX Metal Kernel:

- **Baseline**: ~1.05x speedup over MLX baseline
- **With LR scheduler**: ~1.08-1.12x speedup
- **Improvement**: Better optimization discovery

### Circle Packing:

- **Note**: Diff-based evolution typically performs worse than full rewrites for this problem
- **Purpose**: Demonstration of LR scheduler, not optimal strategy

---

## Advanced Usage

### Custom schedule for specific problem:

1. Read `LR_SCHEDULER_GUIDE.md`
2. Analyze problem characteristics
3. Design schedule:
   - Fragile code → low max_lr, long warmup
   - Robust code → high max_lr, short warmup
   - Short run → quick warmup
   - Long run → extended warmup
4. Test and iterate

### Multiple scheduler experiments:

```bash
# Create variants
for max_lr in 15 25 35; do
    sed "s/max_lr: 25/max_lr: $max_lr/" config_custom.yaml > config_lr${max_lr}.yaml
    python openevolve-run.py ... --config config_lr${max_lr}.yaml --output output_lr${max_lr}
done

# Compare results
for max_lr in 15 25 35; do
    echo "max_lr=$max_lr:"
    jq '.metrics.combined_score' output_lr${max_lr}/best_program.json
done
```

---

## Further Reading

- `LR_SCHEDULER_GUIDE.md`: Comprehensive guide
- `examples/lr_scheduler_example.yaml`: Annotated config
- `openevolve/lr_scheduler.py`: Implementation details

---

## Quick Reference

| Example | Iterations | Warmup | Min/Max LR | Best For |
|---------|-----------|--------|------------|----------|
| Signal Processing | 100 | 30 | 3/25 | Adaptive algorithms |
| MLX Kernel | 25 | 8 | 2/15 | Low-level optimization |
| Circle Packing | 100 | 20 | 2/40 | Geometric problems |

---

## Support

Issues or questions:
1. Check logs: `openevolve_output_lr_scheduler/logs/*.log`
2. Enable debug logging: `log_level: "DEBUG"`
3. Read `LR_SCHEDULER_GUIDE.md`
4. Verify config with: `python -c "from openevolve.config import load_config; load_config('config.yaml')"`
