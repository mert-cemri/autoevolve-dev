# Learning Rate Scheduler Guide

## Overview

The Learning Rate Scheduler controls the **maximum number of line changes (M)** allowed per evolution iteration. This is analogous to learning rate scheduling in deep learning, where early iterations use larger "mutation steps" for exploration, and later iterations use smaller steps for fine-tuning.

## How It Works

### Architecture Flow

```
Config (YAML)
    ↓
LRSchedulerConfig
    ↓
LearningRateScheduler (get_lr(iteration) → M)
    ↓
Database Snapshot (max_line_changes = M)
    ↓
Worker Process
    ↓
PromptSampler (builds mutation budget string)
    ↓
LLM sees: "You have a budget of M line changes for this iteration"
```

### What the LLM Sees

When `max_line_changes=10`:

```markdown
## Mutation Budget
You have a budget of **10 line changes** for this iteration.
Keep your changes focused and within this budget.

You MUST use the exact SEARCH/REPLACE diff format...
```

When `max_line_changes=None` or `diff_based_evolution=false`:
- No mutation budget message appears
- LLM can make unlimited changes (or full rewrites)

---

## Example Configurations

### 1. Signal Processing (Adaptive Filtering)

**File**: `examples/signal_processing/config_custom.yaml`

**Strategy**: Conservative start → Aggressive exploration → Fine-tuning

```yaml
lr_scheduler:
  scheduler_type: "warmup_cosine"
  initial_lr: 5
  min_lr: 3          # Never go below 3 lines
  max_lr: 25         # Peak at 25 lines
  warmup_iterations: 30  # First 30 iterations
  cosine_cycles: 1.0
```

**Schedule Progression** (100 iterations):
- **Iteration 0**: M = 3 (start conservative, don't break filter)
- **Iteration 15**: M = 14 (ramping up)
- **Iteration 30**: M = 25 (peak exploration - try new filter types)
- **Iteration 65**: M = 14 (decaying - refine parameters)
- **Iteration 99**: M = 3 (fine-tune filter coefficients)

**Rationale**: Signal processing algorithms are sensitive. Start small to avoid breaking the filtering logic, gradually explore different filtering techniques (Kalman, wavelets, etc.), then fine-tune parameters.

---

### 2. MLX Metal Kernel Optimization

**File**: `examples/mlx_metal_kernel_opt/config.yaml`

**Strategy**: Very conservative (Metal kernels are fragile!)

```yaml
lr_scheduler:
  scheduler_type: "warmup_cosine"
  initial_lr: 3
  min_lr: 2          # Minimum 2 lines
  max_lr: 15         # Moderate peak at 15 lines
  warmup_iterations: 8   # Quick warmup (only 25 total iterations)
  cosine_cycles: 1.0
```

**Schedule Progression** (25 iterations):
- **Iteration 0**: M = 2 (avoid breaking Metal compilation)
- **Iteration 4**: M = 8 (halfway through warmup)
- **Iteration 8**: M = 15 (peak - explore optimization patterns)
- **Iteration 16**: M = 9 (decaying)
- **Iteration 24**: M = 2 (final fine-tuning)

**Rationale**: Metal kernels have strict syntax requirements and are easy to break. Use very conservative bounds. The short run (25 iterations) requires quick warmup.

---

### 3. Circle Packing (Geometric Optimization)

**File**: `examples/circle_packing/config_custom.yaml`

**Note**: Currently uses `diff_based_evolution: false` (full rewrites), so LR scheduler is **inactive**.

```yaml
# INACTIVE - only works with diff_based_evolution: true
lr_scheduler:
  scheduler_type: "warmup_cosine"
  initial_lr: 10
  min_lr: 2
  max_lr: 40         # Aggressive peak
  warmup_iterations: 20
  cosine_cycles: 1.0
```

**Schedule Progression** (if diff-based were enabled):
- **Iteration 0**: M = 2 (bootstrap)
- **Iteration 10**: M = 21 (halfway through warmup)
- **Iteration 20**: M = 40 (peak - explore packing strategies)
- **Iteration 60**: M = 21 (decaying)
- **Iteration 99**: M = 2 (fine-tune positions/radii)

**To activate**: Change `diff_based_evolution: false` → `true` in config.

---

## Available Scheduler Types

### 1. Constant

```yaml
lr_scheduler:
  scheduler_type: "constant"
  initial_lr: 10
```

**Behavior**: M = 10 for all iterations (baseline, no scheduling)

---

### 2. Linear Decay

```yaml
lr_scheduler:
  scheduler_type: "linear"
  initial_lr: 20
  final_lr: 5
```

**Behavior**: Linear decrease from 20 → 5 over all iterations

---

### 3. Cosine Annealing

```yaml
lr_scheduler:
  scheduler_type: "cosine"
  min_lr: 2
  max_lr: 30
  cosine_cycles: 1.0
```

**Behavior**: Smooth cosine decay from max_lr → min_lr

---

### 4. Warmup + Cosine (Recommended)

```yaml
lr_scheduler:
  scheduler_type: "warmup_cosine"
  min_lr: 3
  max_lr: 25
  warmup_iterations: 30
  cosine_cycles: 1.0
```

**Behavior**:
- **Phase 1** (iterations 0-30): Linear increase from min_lr → max_lr
- **Phase 2** (iterations 30-end): Cosine decay from max_lr → min_lr

---

### 5. Step Decay

```yaml
lr_scheduler:
  scheduler_type: "step"
  initial_lr: 20
  step_size: 50      # Decay every 50 iterations
  gamma: 0.5         # Multiply by 0.5 each step
```

**Behavior**:
- Iterations 0-49: M = 20
- Iterations 50-99: M = 10
- Iterations 100-149: M = 5
- etc.

---

## Tuning Guidelines

### When to Use Large M (20-50 lines)

- **Early exploration** of fundamentally different approaches
- Problems where dramatic restructuring helps (algorithms, architectures)
- Robust code that's hard to break (e.g., pure Python math functions)

### When to Use Small M (2-10 lines)

- **Fine-tuning** parameters or constants
- Fragile code (kernels, low-level optimizations)
- End of evolution run (convergence phase)
- Code with strict syntax requirements

### When to Use Warmup

- **Always recommended** for most problems
- Prevents destructive early changes
- Allows gradual exploration
- Mimics successful deep learning practice

### Warmup Duration

- **Short runs** (25-50 iterations): warmup = 20-40% of total (e.g., 10-20 iterations)
- **Medium runs** (100-200 iterations): warmup = 20-30% of total (e.g., 30-50 iterations)
- **Long runs** (500+ iterations): warmup = 10-20% of total (e.g., 50-100 iterations)

### Min/Max Bounds

**min_lr**:
- Typical: 2-3 lines (enough to change a parameter or simple logic)
- Never go below 1 (no evolution)

**max_lr**:
- Conservative problems (kernels): 10-15 lines
- Standard problems (algorithms): 20-30 lines
- Aggressive exploration: 40-50 lines

---

## Visualization

Run the visualization script to see the schedules:

```bash
cd examples
python visualize_lr_schedules.py
```

This generates:
1. **Plot**: `lr_schedules_comparison.png` showing all three schedules
2. **Console output**: Detailed schedule breakdowns

---

## When LR Scheduler Is Active

### Active (✓):
- `diff_based_evolution: true` in config
- LR scheduler configuration present in YAML
- Prompt shows mutation budget to LLM

### Inactive (✗):
- `diff_based_evolution: false` (full rewrites only)
- No `lr_scheduler` section in config (defaults to constant M=10)

---

## Advanced: Custom Schedules

For custom behavior, modify `openevolve/lr_scheduler.py`:

```python
def _custom_schedule(self, t: int) -> int:
    """Your custom schedule logic"""
    # Example: exponential decay
    lr = self.config.max_lr * (0.95 ** t)
    return max(int(lr), self.config.min_lr)
```

Then use:

```yaml
lr_scheduler:
  scheduler_type: "custom"  # Add to supported types
```

---

## Checkpointing Limitation

**Current**: Scheduler state (current_iteration counter) is **not** saved in checkpoints.

**Impact**: If you resume from iteration 50, the scheduler **restarts** from iteration 0.

**Workaround**: For now, complete runs without resuming, or accept schedule reset on resume.

**Future**: Add scheduler state to checkpoint metadata.

---

## Best Practices

1. **Start with warmup_cosine**: Works well for most problems
2. **Conservative bounds**: Better to be too small than too large
3. **Longer warmup for fragile code**: Metal kernels, low-level optimizations
4. **Monitor logs**: Check if LLM respects the budget (optional validation)
5. **Experiment**: Try different schedules and compare final scores

---

## Example Commands

### Signal Processing with LR Scheduling

```bash
cd examples/signal_processing
bash run_custom.sh
```

The scheduler will:
- Start at 3 lines (conservative)
- Ramp to 25 lines over 30 iterations (explore filtering techniques)
- Decay to 3 lines by iteration 100 (fine-tune parameters)

### MLX Kernel with LR Scheduling

```bash
cd examples/mlx_metal_kernel_opt
python -m openevolve.cli initial_program.py evaluator.py --config config.yaml
```

The scheduler will:
- Start at 2 lines (avoid breaking Metal)
- Peak at 15 lines at iteration 8 (explore optimizations)
- Decay to 2 lines by iteration 25 (final tuning)

---

## Theory: Why This Works

### Analogy to Deep Learning

| Deep Learning | Code Evolution |
|---------------|----------------|
| Learning Rate α | Max Line Changes M |
| Large α early | Large M early (exploration) |
| Small α late | Small M late (fine-tuning) |
| Warmup prevents instability | Warmup prevents breaking code |
| Cosine decay smooth convergence | Cosine decay smooth refinement |

### Multi-Phase Evolution

**Phase 1 - Exploration** (large M):
- Try fundamentally different approaches
- Discover novel algorithmic structures
- Escape local optima

**Phase 2 - Refinement** (medium M):
- Improve promising approaches
- Balance exploration/exploitation

**Phase 3 - Convergence** (small M):
- Fine-tune parameters
- Polish implementation details
- Stable improvements only

---

## Debugging

### Check if scheduler is active:

```bash
grep "max_line_changes" openevolve_output/logs/*.log
```

Should see:
```
Iteration 0: max_line_changes=3
Iteration 1: max_line_changes=3
Iteration 2: max_line_changes=4
...
```

### Check LLM prompts:

Enable prompt logging in config:

```yaml
database:
  log_prompts: true
```

Then check prompts for "Mutation Budget" section.

---

## FAQ

**Q: Does this enforce the line limit?**
A: No, it's a soft constraint via the prompt. The LLM is instructed to respect the budget but not strictly validated.

**Q: Can I add strict enforcement?**
A: Yes, use `count_line_changes()` from `openevolve.utils` to validate LLM responses and reject violations.

**Q: What if I want dynamic M based on score?**
A: Currently not supported. M is deterministic based on iteration number only. Could extend scheduler to accept score feedback.

**Q: Does this work with full rewrites?**
A: No, only with `diff_based_evolution: true`. Full rewrites ignore line count limits.

---

## References

- AlphaEvolve paper: Uses similar adaptive mutation magnitude
- Deep learning LR scheduling: Warmup + cosine decay is standard
- Evolutionary algorithms: Adaptive mutation rates improve convergence
