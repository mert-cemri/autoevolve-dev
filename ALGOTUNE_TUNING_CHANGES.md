# AlgoTune Configuration Tuning - Changes Summary

## Objective
Fine-tune learning rate (mutation budget) and context tracking for AlgoTune experiments to improve exploration effectiveness while maintaining fairness (no domain-specific prompts added).

## Changes Applied

### 1. **Increased Context Window** ✅
**File**: `openevolve/prompt/sampler.py`
**Change**: Line 395
```python
# BEFORE
selected_previous = previous_programs[-min(3, len(previous_programs)) :]

# AFTER
selected_previous = previous_programs[-min(10, len(previous_programs)) :]
```

**Impact**:
- LLM now sees last **10 attempts** instead of 3
- Better understanding of what's been tried
- Can track patterns: "Tried FFT → 148x speedup, tried Numba → failed"
- Reduces repetition of failed approaches

---

### 2. **Increased Mutation Budget (Learning Rate)** ✅
**Files**: All AlgoTune `config_autoev_*.yaml` files + default templates
**Change**: `max_lr: 10 → 25`

```yaml
# BEFORE
lr_scheduler:
  scheduler_type: warmup_cosine
  initial_lr: 3
  min_lr: 2
  max_lr: 10       # Old limit
  warmup_iterations: 15
  cosine_cycles: 1.0

# AFTER
lr_scheduler:
  scheduler_type: warmup_cosine
  initial_lr: 3
  min_lr: 2
  max_lr: 25       # NEW: Allows larger algorithmic changes
  warmup_iterations: 15
  cosine_cycles: 1.0
```

**Updated Files** (16 configs):
- `examples/algotune/affine_transform_2d/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/convolve2d_full_fill/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/eigenvectors_complex/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/fft_cmplx_scipy_fftpack/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/fft_convolution/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/lu_factorization/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/polynomial_real/config_autoev_{gemini,openai}.yaml`
- `examples/algotune/psd_cone_projection/config_autoev_{gemini,openai}.yaml`
- `default_configs/config-default-autoev_{gemini,openai}.yaml` (templates)

**Impact**:
- Enables advanced algorithmic changes during exploration phase
- **Before (max 10 lines)**: Can do library swaps, JIT decorators, simple FFT
- **After (max 25 lines)**: Can also implement Winograd convolution, overlap-add, custom kernels, block processing

---

## How the LR Schedule Works

The `warmup_cosine` scheduler:

1. **Warmup phase** (iterations 0-15): Linearly increase from `min_lr=2` to `max_lr=25`
2. **Cosine decay** (iterations 16-100): Gradually decrease from 25 back to `min_lr=2`

**Timeline**:
- Iteration 0-7: 2-13 lines (ramping up)
- Iteration 8-15: 14-25 lines (peak exploration - **NEW range enabled**)
- Iteration 16-50: 15-25 lines (high mutation budget continues)
- Iteration 51-100: 6-14 lines (gradual refinement)

This means:
- **Early iterations**: Small changes for initial improvements
- **Mid iterations**: Large changes for algorithmic exploration (**this is the new capability**)
- **Late iterations**: Small changes for fine-tuning

---

## Expected Impact

### For Convolve2D (and similar numerical problems)

**Current Best**: 148x speedup (FFT-based convolution)

**Now Enabled** (with 25-line budget):
1. **Winograd convolution** (~30 lines)
   - Fewer multiplications for small kernels
   - Expected: 2-4x additional speedup over FFT for 8×8 kernels
   - **Total potential**: 300-600x speedup

2. **Overlap-add/overlap-save** (~35 lines)
   - Memory-efficient processing for huge arrays
   - Expected: Same speed, better memory usage

3. **Custom JIT kernel with loop tiling** (~40 lines)
   - Cache-optimized blocking
   - Expected: 1.5-3x over FFT
   - **Total potential**: 200-450x speedup

4. **Multi-threaded block processing** (~30 lines)
   - Parallel computation across cores
   - Expected: 4-8x on 8-core machine
   - **Total potential**: 600-1200x speedup

### Across All AlgoTune Tasks

| Optimization Type | Lines Needed | Old Budget (max 10) | New Budget (max 25) |
|-------------------|--------------|---------------------|---------------------|
| Library swap | 1-2 | ✅ Enabled | ✅ Enabled |
| JIT decorator | 2-3 | ✅ Enabled | ✅ Enabled |
| Simple FFT | 4-8 | ✅ Enabled | ✅ Enabled |
| Advanced algorithms | 15-30 | ❌ **Blocked** | ✅ **Now Enabled** |
| Custom kernels | 30-50 | ❌ **Blocked** | ⚠️ Partially enabled |

**Expected improvement**:
- Baseline (old): 50-200x speedups
- New potential: 200-1000x speedups for problems where advanced algorithms apply

---

## Fairness Considerations

### What We DID Change:
✅ Context window (3 → 10 attempts) - **fair**, benefits all problems equally
✅ Mutation budget (10 → 25 lines) - **fair**, benefits all problems equally
✅ Applied consistently across ALL AlgoTune examples

### What We DID NOT Change:
❌ **NO domain-specific prompts** - did not add "for convolution, try Winograd"
❌ **NO problem-specific guidance** - kept all hints generic
❌ **NO special cases** - same config changes for all 8 AlgoTune tasks

This maintains fairness while giving the LLM more capacity to explore complex algorithmic changes.

---

## Verification

All changes verified:
```bash
# Context window
grep "selected_previous = previous_programs" openevolve/prompt/sampler.py
# Output: selected_previous = previous_programs[-min(10, len(previous_programs)) :]

# AlgoTune configs updated
grep -r "max_lr: 25" examples/algotune/*/config_autoev_*.yaml | wc -l
# Output: 16 (all 8 examples × 2 LLM providers)

# Default templates updated
grep "max_lr: 25" default_configs/config-default-autoev-*.yaml | wc -l
# Output: 2 (Gemini and OpenAI templates)
```

---

## Testing Recommendations

To validate these changes, run:

```bash
# Test convolve2d with new config
bash run_openai_experiments.sh algotune/convolve2d_full_fill autoev 42

# Compare with old results
# Old: ~148x speedup (combined_score: 0.951)
# Target: 300-600x speedup (combined_score: 0.98+)
```

Monitor:
1. **Speedup improvements**: Should see higher than 148x
2. **Code diversity**: Should see more varied approaches (Winograd, overlap-add, etc.)
3. **Exploration effectiveness**: Higher improvement rates during iterations 8-50

---

## Rollback (if needed)

To revert changes:

```bash
# Revert context window
cd /Users/mertcemri/Desktop/research/finalauto/autoevolve
git checkout openevolve/prompt/sampler.py

# Revert AlgoTune configs
for file in examples/algotune/*/config_autoev_*.yaml; do
  sed -i '' 's/max_lr: 25  # Increased.*/max_lr: 10/' "$file"
done

# Revert default templates
sed -i '' 's/max_lr: 25  # Increased.*/max_lr: 10/' default_configs/config-default-autoev-*.yaml
```
