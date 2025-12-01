# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
from scipy.signal import medfilt, butter, filtfilt
# Using scipy.signal for robust median prefilter and zero-phase filtering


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
    Two-stage robust zero-phase filtering with adaptive cutoff and endpoint correction.

    Pipeline:
    1) Median prefilter (kernel=3) to remove isolated spikes.
    2) Adaptive Butterworth lowpass with zero-phase filtfilt; cutoff is set from a
       robust noise estimate (MAD of first differences) and clipped into [0.02, 0.45]
       (fraction of Nyquist). Order kept small (3) for stability.
    3) Local linear endpoint correction on the last window to reduce any residual end bias.
    4) Return y[window_size-1:] to match sliding-window output length.

    Fallback: If the input is too short for filtfilt padding, use a safe moving average.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    W = window_size

    # Stage 1: Median prefilter (robust spike suppression)
    x_med = medfilt(x, kernel_size=3)

    # Robust noise estimate from first differences
    dx = np.diff(x_med)
    mad = np.median(np.abs(dx)) if dx.size > 0 else 0.0
    noise_sigma = 1.4826 * mad
    baseline_sigma = 1e-3  # small baseline to normalize noise scale
    noise_ratio = float(np.clip(noise_sigma / (baseline_sigma + 1e-12), 0.0, 3.0))

    # Adaptive cutoff selection (normalized to Nyquist)
    base_cutoff = 0.15
    k = 0.04
    cutoff_norm = float(np.clip(base_cutoff - k * noise_ratio, 0.02, 0.45))

    # Stage 2: Butterworth low-pass + zero-phase filtfilt
    order = 3
    b, a = butter(order, cutoff_norm, btype="low", analog=False)

    # filtfilt requires enough samples for internal padding; fallback if too short
    padlen = 3 * (max(len(a), len(b)) - 1)
    if n <= padlen + 1:
        return adaptive_filter(x, W)

    y0 = filtfilt(b, a, x_med)

    # Endpoint linear correction on the last window to further reduce any residual lag
    t = np.arange(W, dtype=float)
    Sx = t.sum()
    Sxx = float((t * t).sum())
    denom = W * Sxx - Sx * Sx + 1e-12
    w_last = x[-W:]
    Sy = float(w_last.sum())
    Sxy = float(np.dot(t, w_last))
    b_lin = (W * Sxy - Sx * Sy) / denom
    a_lin = (Sy - b_lin * Sx) / W
    y_lin_end = a_lin + b_lin * (W - 1.0)
    # Blend linear extrapolation into the final filtered sample
    y0[-1] = 0.7 * y0[-1] + 0.3 * y_lin_end

    # Trim start to match sliding window output length
    y = y0[W - 1:]
    return y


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
