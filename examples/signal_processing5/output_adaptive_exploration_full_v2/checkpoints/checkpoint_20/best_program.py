# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using sliding window approach.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    x = np.asarray(x, dtype=float)
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Use a robust trimmed mean to suppress outliers while preserving structure
    windows = np.lib.stride_tricks.sliding_window_view(x, window_shape=window_size)
    # Trim 10% on each side (robust against spikes)
    trim = int(np.floor(0.1 * window_size))
    if trim > 0 and (window_size - 2 * trim) > 0:
        sorted_windows = np.sort(windows, axis=-1)
        trimmed = sorted_windows[:, trim : window_size - trim]
        y = trimmed.mean(axis=-1)
    else:
        # Fallback to mean if window too small to trim
        y = windows.mean(axis=-1)

    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced, causal trend-preserving filter with adaptive one-step prediction and
    anti-reversal hysteresis. It uses locally weighted linear regression (triangular
    weights) to estimate slope, then adaptively blends between current-time and
    one-step-ahead predictions based on local SNR, while suppressing small noisy
    directional flips.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window

    Returns:
        y: Filtered output signal (length len(x) - window_size + 1)
    """
    x = np.asarray(x, dtype=float)
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Local linear regression setup on each window
    W = window_size
    t = np.arange(W, dtype=float)  # 0..W-1
    X = np.stack([np.ones(W, dtype=float), t], axis=1)  # (W,2)

    # Triangular weights to emphasize recency but keep linear-trend preservation
    w = np.arange(1, W + 1, dtype=float)
    XTW = (X * w[:, None]).T
    A = X.T @ (X * w[:, None])
    M = np.linalg.pinv(A) @ XTW  # (2,W); maps window -> [intercept, slope]

    # Build evaluation filters at t0 = W-1 (now) and t0 = W (one step ahead)
    c_now = np.array([1.0, float(W - 1)])
    c_fwd = np.array([1.0, float(W)])
    h_now = (c_now @ M).astype(float)  # (W,)
    h_fwd = (c_fwd @ M).astype(float)  # (W,)
    g_slope = M[1]                     # slope estimator coefficients (W,)

    # Windows
    windows = np.lib.stride_tricks.sliding_window_view(x, window_shape=W)  # (N-W+1, W)

    # Predictions
    y_now = windows @ h_now
    y_fwd = windows @ h_fwd

    # Adaptive blend factor alpha in [0,1] from local SNR
    # Robust noise scale from first-difference MAD within each window
    diffs = np.abs(np.diff(windows, axis=1))
    mad = np.median(diffs, axis=1) + 1e-9
    sigma = 1.4826 * mad
    slope = windows @ g_slope
    alpha = np.clip(np.abs(slope) / (np.abs(slope) + sigma), 0.0, 1.0)

    # Blend toward one-step prediction when trend dominates local noise
    y = (1.0 - alpha) * y_now + alpha * y_fwd

    # Anti-jitter hysteresis to penalize false reversals (small, noise-induced flips)
    thr = 2.0 * sigma
    for i in range(1, y.shape[0]):
        dy = y[i] - y[i - 1]
        if i > 1:
            prev_dy = y[i - 1] - y[i - 2]
            if prev_dy * dy < 0.0 and abs(dy) < thr[i]:
                # Suppress tiny reversals: hold position (zero-velocity update)
                y[i] = y[i - 1]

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