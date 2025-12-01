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

    # Vectorized moving average via cumulative sum (O(1) per window)
    csum = np.cumsum(np.concatenate(([0.0], x)))
    y = (csum[window_size:] - csum[:-window_size]) / window_size
    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced version with trend preservation using local linear regression (WLS)
    fused with a lightweight adaptive alpha-beta smoother for minimal lag and
    fewer spurious reversals.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    W = window_size
    # Exponentially decaying weights toward the past to emphasize recency
    t = np.arange(W, dtype=float)
    w = np.exp(np.linspace(-2.0, 0.0, W))

    # Precompute weighted sums constants for WLS
    S_w = np.sum(w)
    S_t = np.sum(w * t)
    S_t2 = np.sum(w * t * t)
    denom = S_w * S_t2 - S_t * S_t

    # Compute sliding weighted sums via convolution (vectorized across all windows)
    S_y = np.convolve(x, w[::-1], mode="valid")
    S_ty = np.convolve(x, (w * t)[::-1], mode="valid")

    # Closed-form weighted least squares for linear model y = a + b t
    b = (S_w * S_ty - S_t * S_y) / (denom + 1e-12)
    a = (S_y - b * S_t) / S_w

    # Predict at the most recent point in the window (t = W - 1)
    y = a + b * (W - 1)

    # Alpha-beta smoothing on WLS outputs to reduce jitter and false reversals
    n = len(y)
    if n == 0:
        return y
    y_est = np.empty_like(y)

    alpha0 = 2.0 / (W + 1.0)
    beta0 = 2.0 * alpha0 / (W + 1.0)
    a_min, a_max = 0.03, 0.9
    b_min, b_max = 0.001, 0.5

    pos = y[0]
    vel = b[0] if n > 0 else 0.0

    r_var = 1e-6
    lam = min(0.5, alpha0)

    for k in range(n):
        # One-step prediction to minimize lag
        pos_pred = pos + vel

        # Innovation on position
        r = y[k] - pos_pred

        # Update residual variance (EMA) for adaptive gains
        r_var = (1.0 - lam) * r_var + lam * (r * r)
        sigma = (r_var + 1e-12) ** 0.5
        ratio = abs(r) / (sigma + 1e-12)
        if ratio > 4.0:
            ratio = 4.0

        # Adaptive gains: responsive when residuals are large, smooth when small
        alpha = alpha0 * (1.0 + 0.6 * ratio)
        beta = beta0 * (1.0 + 0.6 * ratio)
        if alpha < a_min: alpha = a_min
        if alpha > a_max: alpha = a_max
        if beta < b_min: beta = b_min
        if beta > b_max: beta = b_max

        # Incorporate WLS slope as a weak velocity measurement
        vel_meas = b[k]
        vel_candidate = vel + beta * r + 0.1 * (vel_meas - vel)

        # Hysteresis to discourage noise-induced slope reversals
        if vel * vel_candidate < 0.0 and abs(r) < sigma:
            vel_candidate = 0.7 * vel + 0.3 * (vel + beta * r)

        # Update state with mild slope damping to reduce jitter
        pos = pos_pred + alpha * r
        vel = 0.85 * vel + 0.15 * vel_candidate

        y_est[k] = pos

    return y_est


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