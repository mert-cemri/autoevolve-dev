# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This implementation uses robust and trend-preserving strategies:
- Basic: rolling median for robustness against outliers.
- Enhanced: local linear regression (least squares) per window predicting the last sample.
"""
import numpy as np


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using a robust rolling median.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    if window_size == 1:
        return x.copy()

    try:
        windows = np.lib.stride_tricks.sliding_window_view(x, window_size)
        y = np.median(windows, axis=-1)
    except AttributeError:
        # Fallback if sliding_window_view is unavailable
        output_length = len(x) - window_size + 1
        y = np.empty(output_length, dtype=float)
        for i in range(output_length):
            y[i] = np.median(x[i : i + window_size])
    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced version with trend preservation using local linear regression
    combined with an adaptive scalar Kalman smoother at the window endpoint.
    This reduces noise and false reversals while keeping lag minimal.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    W = int(window_size)
    if W == 1:
        return x.copy()

    N = len(x)
    out_len = N - W + 1

    # Precompute cumulative sums for O(1) window statistics
    j = np.arange(N, dtype=float)
    csum_x = np.cumsum(x)
    csum_jx = np.cumsum(j * x)
    csum_x2 = np.cumsum(x * x)

    # Sliding sums over windows [i, i+W-1]
    S0 = csum_x[W - 1 :] - np.r_[0.0, csum_x[:-W]]        # sum(y)
    S1_abs = csum_jx[W - 1 :] - np.r_[0.0, csum_jx[:-W]]  # sum(j * y)
    S2 = csum_x2[W - 1 :] - np.r_[0.0, csum_x2[:-W]]      # sum(y^2)

    i = np.arange(out_len, dtype=float)
    # Convert absolute index-weighted sum to local t-weighted sum where t=0..W-1
    Sum_ty = S1_abs - i * S0

    sum_t = W * (W - 1) / 2.0
    sum_t2 = (W - 1) * W * (2 * W - 1) / 6.0
    D = W * sum_t2 - (sum_t ** 2)
    if D == 0:
        return adaptive_filter(x, window_size)

    # Local linear regression parameters per window
    slope = (W * Sum_ty - sum_t * S0) / D
    intercept = (S0 - slope * sum_t) / W

    # Endpoint prediction (t = W-1) to minimize lag
    y_meas = intercept + slope * (W - 1)

    # Window variance as measurement noise proxy
    mu = S0 / W
    var = np.maximum(S2 / W - mu * mu, 1e-9)

    # Adaptive scalar Kalman filter on endpoint predictions
    q0, q1 = 1e-4, 1e-2  # base and slope-dependent process noise
    xhat = y_meas[0]
    P = var[0]
    out = np.empty_like(y_meas)
    out[0] = xhat
    prev_d = 0.0
    for k in range(1, out_len):
        Q = q0 + q1 * (slope[k] * slope[k])
        P = P + Q
        R = var[k]
        K = P / (P + R)
        xhat = xhat + K * (y_meas[k] - xhat)
        P = (1.0 - K) * P

        # Hysteresis: damp small, noise-induced slope reversals
        d = xhat - out[k - 1]
        if prev_d != 0.0 and d * prev_d < 0 and abs(d) < 1.5 * np.sqrt(R):
            d = 0.5 * prev_d
            xhat = out[k - 1] + d

        out[k] = xhat
        prev_d = d

    return out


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