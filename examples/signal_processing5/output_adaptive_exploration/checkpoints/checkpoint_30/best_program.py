# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This version implements:
- A prefix-sum (integral image) strategy for the basic filter to compute moving
  averages in O(1) per window (no explicit per-window averaging loop).
- A local least-squares linear regression (LLS) per window for trend preservation.
  It predicts the value at the end of each window to minimize phase lag while
  preserving local trends and dynamics.
"""
import numpy as np


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using a prefix-sum optimized moving average.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    x_arr = np.asarray(x, dtype=float)
    n = len(x_arr)
    if n < window_size:
        raise ValueError(f"Input signal length ({n}) must be >= window_size ({window_size})")

    if window_size == 1:
        return x_arr.copy()

    # Prefix sums for O(1) range mean computation
    csum = np.cumsum(x_arr, dtype=float)
    csum_padded = np.concatenate(([0.0], csum))

    # Range sums for each window [i, i+W-1]
    sums = csum_padded[window_size:] - csum_padded[:-window_size]
    y = sums / window_size
    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced version with trend preservation using local least-squares linear regression.

    Fits a line y = m*t + b within each window and outputs the prediction at the
    window's last index (causal alignment), preserving local trends better than
    simple averaging.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window

    Returns:
        y: Filtered output signal
    """
    x_arr = np.asarray(x, dtype=float)
    n = len(x_arr)
    W = int(window_size)

    if n < W:
        raise ValueError(f"Input signal length ({n}) must be >= window_size ({W})")

    # Special-case W == 1 to avoid degenerate regression
    if W == 1:
        return x_arr.copy()

    out_len = n - W + 1

    # Indices
    idx = np.arange(n, dtype=float)

    # Prefix sums for fast windowed sums
    csum_x = np.cumsum(x_arr, dtype=float)
    csum_jx = np.cumsum(idx * x_arr, dtype=float)
    csum_x2 = np.cumsum(x_arr * x_arr, dtype=float)



    # Vectorized window sums for all i
    starts = np.arange(out_len, dtype=int)
    ends = starts + W - 1

    # Sum_x over each window
    sum_x = csum_x[ends] - np.where(starts > 0, csum_x[starts - 1], 0.0)
    # Sum_(j*x_j) over each window
    sum_jx = csum_jx[ends] - np.where(starts > 0, csum_jx[starts - 1], 0.0)
    # Sum of squares for noise estimate
    sum_x2 = csum_x2[ends] - np.where(starts > 0, csum_x2[starts - 1], 0.0)

    # Closed-form sums of indices and indices^2 over [i, i+W-1]
    # Sum j from a..b: T(b) - T(a-1), T(n) = n(n+1)/2
    a = starts.astype(float)
    b = ends.astype(float)
    tri = lambda z: z * (z + 1.0) / 2.0
    sqs = lambda z: z * (z + 1.0) * (2.0 * z + 1.0) / 6.0

    sum_j = tri(b) - tri(a - 1.0)
    sum_j2 = sqs(b) - sqs(a - 1.0)

    # Denominator for slope: W*sum(j^2) - (sum j)^2
    denom = W * sum_j2 - (sum_j * sum_j)

    # Numerical safety: if denom is (near) zero, fallback to last-sample prediction
    eps = np.finfo(float).eps
    safe = np.abs(denom) > eps

    # Initialize output
    y = np.empty(out_len, dtype=float)

    # Compute slope and intercept where safe
    m = np.zeros(out_len, dtype=float)
    b0 = np.zeros(out_len, dtype=float)

    m[safe] = (W * sum_jx[safe] - sum_j[safe] * sum_x[safe]) / denom[safe]
    b0[safe] = (sum_x[safe] - m[safe] * sum_j[safe]) / W

    # Predict at last index of each window (end-aligned)
    y[safe] = m[safe] * b[safe] + b0[safe]

    # Fallback: if denom is ill-conditioned, output last sample in the window
    if np.any(~safe):
        # Equivalent to a causal hold when regression is unstable
        y[~safe] = x_arr[ends[~safe]]

    # Adaptive, causal EMA post-filter with slope/noise-driven gain and hysteresis
    # Estimate per-window residual noise (SSE) for adaptive smoothing
    SSE = (
        sum_x2
        + (m * m) * sum_j2
        + W * (b0 * b0)
        + 2.0 * m * b0 * sum_j
        - 2.0 * m * sum_jx
        - 2.0 * b0 * sum_x
    )
    noise_std = np.sqrt(np.maximum(SSE / W, eps))
    # Gain: higher when slope dominates noise (responsive), lower in flat/noisy regions (smooth)
    alpha = np.clip(np.abs(m) / (np.abs(m) + 3.0 * noise_std + 1e-12), 0.05, 1.0)

    # Causal recursion to suppress spurious reversals with minimal lag
    y_out = y.copy()
    if out_len > 0:
        y_out[0] = y[0]
        prev_dy = 0.0
        for i in range(1, out_len):
            dy = y[i] - y_out[i - 1]
            a = float(alpha[i])
            # Hysteresis: damp small, noise-scale sign flips
            local_noise = float(max(SSE[i] / W, eps)) ** 0.5
            if np.sign(dy) != np.sign(prev_dy) and abs(dy) < 1.5 * local_noise:
                a *= 0.3
            y_out[i] = y_out[i - 1] + a * dy
            prev_dy = y_out[i] - y_out[i - 1]

    return y_out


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