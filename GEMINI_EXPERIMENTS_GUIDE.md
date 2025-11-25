# Gemini Experiments Guide

This guide shows how to run all vanilla vs autoev experiments with proper output directories.

## Quick Start - Using Helper Script

```bash
# Run any experiment easily:
./run_gemini_experiments.sh <example_name> <variant>

# Examples:
./run_gemini_experiments.sh signal_processing vanilla
./run_gemini_experiments.sh signal_processing autoev
./run_gemini_experiments.sh algotune/fft_convolution vanilla
./run_gemini_experiments.sh algotune/fft_convolution autoev
```

## Output Directory Convention

All outputs follow this naming pattern:
```
examples/<example_name>/openevolve_output_<variant>_gemini
```

Where:
- `<variant>` = `vanilla` or `autoev`
- `gemini` suffix indicates Gemini-3-Pro model

Example outputs:
- `examples/signal_processing/openevolve_output_vanilla_gemini/`
- `examples/signal_processing/openevolve_output_autoev_gemini/`

## Main Examples

### 1. Circle Packing

**Vanilla (Baseline):**
```bash
python openevolve-run.py \
    examples/circle_packing/initial_program.py \
    examples/circle_packing/evaluator.py \
    --config examples/circle_packing/config_vanilla_gemini.yaml \
    --output examples/circle_packing/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv (Advanced):**
```bash
python openevolve-run.py \
    examples/circle_packing/initial_program.py \
    examples/circle_packing/evaluator.py \
    --config examples/circle_packing/config_autoev_gemini.yaml \
    --output examples/circle_packing/openevolve_output_autoev_gemini \
    --iterations 100
```

### 2. MLX Metal Kernel Optimization

**Vanilla:**
```bash
python openevolve-run.py \
    examples/mlx_metal_kernel_opt/initial_program.py \
    examples/mlx_metal_kernel_opt/evaluator.py \
    --config examples/mlx_metal_kernel_opt/config_vanilla_gemini.yaml \
    --output examples/mlx_metal_kernel_opt/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/mlx_metal_kernel_opt/initial_program.py \
    examples/mlx_metal_kernel_opt/evaluator.py \
    --config examples/mlx_metal_kernel_opt/config_autoev_gemini.yaml \
    --output examples/mlx_metal_kernel_opt/openevolve_output_autoev_gemini \
    --iterations 100
```

### 3. Signal Processing

**Vanilla:**
```bash
python openevolve-run.py \
    examples/signal_processing/initial_program.py \
    examples/signal_processing/evaluator.py \
    --config examples/signal_processing/config_vanilla_gemini.yaml \
    --output examples/signal_processing/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/signal_processing/initial_program.py \
    examples/signal_processing/evaluator.py \
    --config examples/signal_processing/config_autoev_gemini.yaml \
    --output examples/signal_processing/openevolve_output_autoev_gemini \
    --iterations 100
```

## AlgoTune Examples

### 4. Affine Transform 2D

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/affine_transform_2d/initial_program.py \
    examples/algotune/affine_transform_2d/evaluator.py \
    --config examples/algotune/affine_transform_2d/config_vanilla_gemini.yaml \
    --output examples/algotune/affine_transform_2d/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/affine_transform_2d/initial_program.py \
    examples/algotune/affine_transform_2d/evaluator.py \
    --config examples/algotune/affine_transform_2d/config_autoev_gemini.yaml \
    --output examples/algotune/affine_transform_2d/openevolve_output_autoev_gemini \
    --iterations 100
```

### 5. Convolve2D Full Fill

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/convolve2d_full_fill/initial_program.py \
    examples/algotune/convolve2d_full_fill/evaluator.py \
    --config examples/algotune/convolve2d_full_fill/config_vanilla_gemini.yaml \
    --output examples/algotune/convolve2d_full_fill/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/convolve2d_full_fill/initial_program.py \
    examples/algotune/convolve2d_full_fill/evaluator.py \
    --config examples/algotune/convolve2d_full_fill/config_autoev_gemini.yaml \
    --output examples/algotune/convolve2d_full_fill/openevolve_output_autoev_gemini \
    --iterations 100
```

### 6. Eigenvectors Complex

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/eigenvectors_complex/initial_program.py \
    examples/algotune/eigenvectors_complex/evaluator.py \
    --config examples/algotune/eigenvectors_complex/config_vanilla_gemini.yaml \
    --output examples/algotune/eigenvectors_complex/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/eigenvectors_complex/initial_program.py \
    examples/algotune/eigenvectors_complex/evaluator.py \
    --config examples/algotune/eigenvectors_complex/config_autoev_gemini.yaml \
    --output examples/algotune/eigenvectors_complex/openevolve_output_autoev_gemini \
    --iterations 100
```

### 7. FFT Complex SciPy FFTPack

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/fft_cmplx_scipy_fftpack/initial_program.py \
    examples/algotune/fft_cmplx_scipy_fftpack/evaluator.py \
    --config examples/algotune/fft_cmplx_scipy_fftpack/config_vanilla_gemini.yaml \
    --output examples/algotune/fft_cmplx_scipy_fftpack/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/fft_cmplx_scipy_fftpack/initial_program.py \
    examples/algotune/fft_cmplx_scipy_fftpack/evaluator.py \
    --config examples/algotune/fft_cmplx_scipy_fftpack/config_autoev_gemini.yaml \
    --output examples/algotune/fft_cmplx_scipy_fftpack/openevolve_output_autoev_gemini \
    --iterations 100
```

### 8. FFT Convolution

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/fft_convolution/initial_program.py \
    examples/algotune/fft_convolution/evaluator.py \
    --config examples/algotune/fft_convolution/config_vanilla_gemini.yaml \
    --output examples/algotune/fft_convolution/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/fft_convolution/initial_program.py \
    examples/algotune/fft_convolution/evaluator.py \
    --config examples/algotune/fft_convolution/config_autoev_gemini.yaml \
    --output examples/algotune/fft_convolution/openevolve_output_autoev_gemini \
    --iterations 100
```

### 9. LU Factorization

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/lu_factorization/initial_program.py \
    examples/algotune/lu_factorization/evaluator.py \
    --config examples/algotune/lu_factorization/config_vanilla_gemini.yaml \
    --output examples/algotune/lu_factorization/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/lu_factorization/initial_program.py \
    examples/algotune/lu_factorization/evaluator.py \
    --config examples/algotune/lu_factorization/config_autoev_gemini.yaml \
    --output examples/algotune/lu_factorization/openevolve_output_autoev_gemini \
    --iterations 100
```

### 10. Polynomial Real

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/polynomial_real/initial_program.py \
    examples/algotune/polynomial_real/evaluator.py \
    --config examples/algotune/polynomial_real/config_vanilla_gemini.yaml \
    --output examples/algotune/polynomial_real/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/polynomial_real/initial_program.py \
    examples/algotune/polynomial_real/evaluator.py \
    --config examples/algotune/polynomial_real/config_autoev_gemini.yaml \
    --output examples/algotune/polynomial_real/openevolve_output_autoev_gemini \
    --iterations 100
```

### 11. PSD Cone Projection

**Vanilla:**
```bash
python openevolve-run.py \
    examples/algotune/psd_cone_projection/initial_program.py \
    examples/algotune/psd_cone_projection/evaluator.py \
    --config examples/algotune/psd_cone_projection/config_vanilla_gemini.yaml \
    --output examples/algotune/psd_cone_projection/openevolve_output_vanilla_gemini \
    --iterations 100
```

**AutoEv:**
```bash
python openevolve-run.py \
    examples/algotune/psd_cone_projection/initial_program.py \
    examples/algotune/psd_cone_projection/evaluator.py \
    --config examples/algotune/psd_cone_projection/config_autoev_gemini.yaml \
    --output examples/algotune/psd_cone_projection/openevolve_output_autoev_gemini \
    --iterations 100
```

## Comparing Results

After running both variants, compare results:

```bash
# View vanilla results
cat examples/signal_processing/openevolve_output_vanilla_gemini/best/best_program_info.json | grep combined_score

# View autoev results
cat examples/signal_processing/openevolve_output_autoev_gemini/best/best_program_info.json | grep combined_score
```

## Batch Running All Experiments

To run all experiments sequentially:

```bash
# Run all vanilla experiments
for example in signal_processing circle_packing mlx_metal_kernel_opt algotune/affine_transform_2d algotune/convolve2d_full_fill algotune/eigenvectors_complex algotune/fft_cmplx_scipy_fftpack algotune/fft_convolution algotune/lu_factorization algotune/polynomial_real algotune/psd_cone_projection; do
    ./run_gemini_experiments.sh "$example" vanilla
done

# Run all autoev experiments
for example in signal_processing circle_packing mlx_metal_kernel_opt algotune/affine_transform_2d algotune/convolve2d_full_fill algotune/eigenvectors_complex algotune/fft_cmplx_scipy_fftpack algotune/fft_convolution algotune/lu_factorization algotune/polynomial_real algotune/psd_cone_projection; do
    ./run_gemini_experiments.sh "$example" autoev
done
```

## Configuration Summary

All experiments use **identical hyperparameters**:

| Parameter | Value |
|-----------|-------|
| LLM | gemini-3-pro-preview |
| Population | 100 |
| Islands | 5 |
| Archive | 20 |
| Temperature | 0.7 |
| Iterations | 100 |
| Migration | Every 5 iterations, 10% rate |

**Only difference**: Vanilla uses standard evolution, AutoEv uses multi-child + LR scheduler + adaptive search.
