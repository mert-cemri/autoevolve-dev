# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
from scipy.signal import wiener


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using sliding window approach.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Initialize output array
    output_length = len(x) - window_size + 1
    y = np.zeros(output_length)

    # Simple moving average as baseline
    for i in range(output_length):
        window = x[i : i + window_size]

        # Basic moving average filter
        y[i] = np.mean(window)

    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Adaptive Wiener + causal EWMA with predictive boost and hysteresis.
    Minimizes lag and false reversals while preserving trend direction.
    Output trimmed to len(x) - window_size + 1.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")
    x = np.asarray(x, dtype=float)
    N = len(x); W = int(window_size); eps = 1e-12

    # Stage 1: lightweight adaptive Wiener denoising
    try:
        x_w = wiener(x, mysize=max(5, W // 2)).astype(float)
    except Exception:
        x_w = x.copy()

    # Rolling variance (trailing W) for adaptation
    def rolling_var(sig, W):
        c1 = np.cumsum(sig, dtype=float); c2 = np.cumsum(sig * sig, dtype=float)
        sumW = c1[W - 1:] - np.concatenate(([0.0], c1[:-W]))
        sumW2 = c2[W - 1:] - np.concatenate(([0.0], c2[:-W]))
        meanW = sumW / W
        varW = np.maximum(sumW2 / W - meanW * meanW, 1e-12)
        out = np.empty(N, dtype=float); out[: W - 1] = varW[0]; out[W - 1 :] = varW
        return out

    local_var = rolling_var(x_w, W); global_var = float(np.var(x_w) + eps)

    # Stage 2: variance-adaptive EWMA with predictive step and hysteresis
    a_min, a_max = 0.05, 0.60
    alpha = a_min + (a_max - a_min) * (local_var / (local_var + global_var))
    y_full = np.empty(N, dtype=float); y_full[0] = x_w[0]
    last_dir = 0

    for t in range(1, N):
        # EWMA proposal + small predictor to cut lag
        y_prop = y_full[t - 1] + alpha[t] * (x_w[t] - y_full[t - 1])
        slope = x_w[t] - x_w[t - 1]
        var_ratio = local_var[t] / (local_var[t] + global_var)
        y_prop += 0.12 * (0.5 + 0.5 * var_ratio) * slope

        dy = y_prop - y_full[t - 1]
        thr = np.sqrt(local_var[t] + eps); tau = 0.5 * thr

        # Soft-threshold small steps
        if abs(dy) <= tau:
            dy = 0.0
        else:
            dy = np.sign(dy) * (abs(dy) - tau)

        # Hysteresis: reject weak sign flips
        sgn = 0 if dy == 0.0 else (1 if dy > 0 else -1)
        if last_dir != 0 and sgn != 0 and sgn != last_dir and abs(dy) < thr:
            dy = 0.0
            sgn = last_dir

        # Step limiting to avoid spikes
        max_step = 3.0 * thr
        dy = float(np.clip(dy, -max_step, max_step))

        y_full[t] = y_full[t - 1] + dy
        if dy != 0.0:
            last_dir = 1 if dy > 0 else -1

    return y_full[W - 1 :]


def process_signal(input_signal, window_size=20, algorithm_type="enhanced"):
    """
    Main signal processing function that applies the selected algorithm.

    Args:
        input_signal: Input time series data
        window_size: Window size for processing
        algorithm_type: Type of algorithm to use ("basic" or "enhanced")

    Returns:
        Filtered signal
    """
    if algorithm_type == "enhanced":
        return enhanced_filter_with_trend_preservation(input_signal, window_size)
    else:
        return adaptive_filter(input_signal, window_size)


# EVOLVE-BLOCK-END


def generate_test_signal(length=1000, noise_level=0.3, seed=42):
    """
    Generate synthetic test signal with known characteristics.

    Args:
        length: Length of the signal
        noise_level: Standard deviation of noise to add
        seed: Random seed for reproducibility

    Returns:
        Tuple of (noisy_signal, clean_signal)
    """
    np.random.seed(seed)
    t = np.linspace(0, 10, length)

    # Create a complex signal with multiple components
    clean_signal = (
        2 * np.sin(2 * np.pi * 0.5 * t)  # Low frequency component
        + 1.5 * np.sin(2 * np.pi * 2 * t)  # Medium frequency component
        + 0.5 * np.sin(2 * np.pi * 5 * t)  # Higher frequency component
        + 0.8 * np.exp(-t / 5) * np.sin(2 * np.pi * 1.5 * t)  # Decaying oscillation
    )

    # Add non-stationary behavior
    trend = 0.1 * t * np.sin(0.2 * t)  # Slowly varying trend
    clean_signal += trend

    # Add random walk component for non-stationarity
    random_walk = np.cumsum(np.random.randn(length) * 0.05)
    clean_signal += random_walk

    # Add noise
    noise = np.random.normal(0, noise_level, length)
    noisy_signal = clean_signal + noise

    return noisy_signal, clean_signal


def run_signal_processing(signal_length=1000, noise_level=0.3, window_size=20):
    """
    Run the signal processing algorithm on a test signal.

    Returns:
        Dictionary containing results and metrics
    """
    # Generate test signal
    noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)

    # Process the signal
    filtered_signal = process_signal(noisy_signal, window_size, "enhanced")

    # Calculate basic metrics
    if len(filtered_signal) > 0:
        # Align signals for comparison (account for processing delay)
        delay = window_size - 1
        aligned_clean = clean_signal[delay:]
        aligned_noisy = noisy_signal[delay:]

        # Ensure same length
        min_length = min(len(filtered_signal), len(aligned_clean))
        filtered_signal = filtered_signal[:min_length]
        aligned_clean = aligned_clean[:min_length]
        aligned_noisy = aligned_noisy[:min_length]

        # Calculate correlation with clean signal
        correlation = np.corrcoef(filtered_signal, aligned_clean)[0, 1] if min_length > 1 else 0

        # Calculate noise reduction
        noise_before = np.var(aligned_noisy - aligned_clean)
        noise_after = np.var(filtered_signal - aligned_clean)
        noise_reduction = (noise_before - noise_after) / noise_before if noise_before > 0 else 0

        return {
            "filtered_signal": filtered_signal,
            "clean_signal": aligned_clean,
            "noisy_signal": aligned_noisy,
            "correlation": correlation,
            "noise_reduction": noise_reduction,
            "signal_length": min_length,
        }
    else:
        return {
            "filtered_signal": [],
            "clean_signal": [],
            "noisy_signal": [],
            "correlation": 0,
            "noise_reduction": 0,
            "signal_length": 0,
        }


if __name__ == "__main__":
    # Test the algorithm
    results = run_signal_processing()
    print(f"Signal processing completed!")
    print(f"Correlation with clean signal: {results['correlation']:.3f}")
    print(f"Noise reduction: {results['noise_reduction']:.3f}")
    print(f"Processed signal length: {results['signal_length']}")
