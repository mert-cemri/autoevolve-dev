# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
from scipy.signal import medfilt, butter, lfilter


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
    Median prefilter + causal Butterworth low-pass + local linear endpoint correction.

    Steps:
    1) Small-kernel median filter to remove isolated spikes (preserves steps).
    2) Low-order causal Butterworth IIR to suppress high-frequency noise.
    3) Per-window linear regression to predict endpoint; blend with low-pass output
       with a noise-adaptive beta to reduce lag without inducing false reversals.

    Returns len(x) - window_size + 1 samples aligned to window endpoints (delay = W-1).
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    n = len(x)
    W = window_size
    n_out = n - W + 1
    eps = 1e-12

    # 1) Median pre-filter (odd, small kernel)
    ks = 3 if W <= 25 else 5
    x_med = medfilt(x, kernel_size=ks)

    # 2) Causal low-order Butterworth low-pass (normalized digital frequency)
    # Adaptive cutoff based on short-time energy proxy (median abs diff vs. overall std)
    mad_diff = np.median(np.abs(np.diff(x_med))) if n > 1 else 0.0
    sigma = np.std(x_med) + eps
    r = float(np.clip(mad_diff / (sigma + eps), 0.0, 1.0))
    # Conservative range to preserve mid-frequency dynamics
    Wn = 0.08 + 0.12 * r  # in (0, 1), normalized to Nyquist
    b, a = butter(N=2, Wn=Wn, btype="low", analog=False)
    y_lp_full = lfilter(b, a, x_med)  # causal

    # 3) Local linear regression per window and endpoint blending
    y = np.zeros(n_out, dtype=float)
    idx = np.arange(W, dtype=float)
    Sx = idx.sum()
    Sxx = float(np.dot(idx, idx))
    denom = W * Sxx - Sx * Sx + eps

    for i in range(n_out):
        w = x_med[i : i + W]
        Sy = w.sum()
        Sxy = float(np.dot(idx, w))
        b_lin = (W * Sxy - Sx * Sy) / denom
        a_lin = (Sy - b_lin * Sx) / W
        y_pred = a_lin + b_lin * (W - 1)  # endpoint prediction (minimal delay)

        # Residual-based adaptivity for blending
        res = w - (a_lin + b_lin * idx)
        var_res = float(np.var(res))
        var_sig = float(np.var(w)) + eps
        # Increase beta when residual noise is large to favor trend extrapolation
        k_beta = 0.8
        beta = float(np.clip(k_beta * (var_res / var_sig), 0.0, 0.6))

        # Causal low-pass output aligned to window endpoint
        y_lp = y_lp_full[i + W - 1]

        # Combined output
        y[i] = (1.0 - beta) * y_lp + beta * y_pred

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
