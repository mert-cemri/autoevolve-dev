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
    Enhanced version with trend preservation and low-lag prediction using
    locally weighted quadratic regression with adaptive trust, momentum,
    and slope-based hysteresis to avoid false reversals.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window

    Returns:
        y: Filtered output signal aligned to the end of each window
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    output_length = len(x) - window_size + 1
    y = np.zeros(output_length)

    # Time index within a window and recency weights
    t = np.arange(window_size)
    weights = np.exp(np.linspace(-2.0, 0.0, window_size))
    weights = weights / np.sum(weights)

    # Hysteresis/step parameters
    k_hys = 1.5   # multiples of local noise to permit sign flip
    k_step = 3.0  # cap step size vs. local noise
    eps = 1e-8

    prev = None
    prev_sign = 0
    prev_slope = 0.0
    flip_cnt = 0

    for i in range(output_length):
        window = x[i : i + window_size].astype(float)

        # Robust noise scale (MAD)
        med = np.median(window)
        sigma = 1.4826 * np.median(np.abs(window - med)) + eps

        # Weighted quadratic fit, emphasize recent samples
        coeffs = np.polyfit(t, window, deg=2, w=weights)

        # Slope at end of window
        t_end = window_size - 1
        slope = 2.0 * coeffs[0] * t_end + coeffs[1]

        # Fit residuals for adaptive trust estimation
        fit_vals = np.polyval(coeffs, t)
        res = window - fit_vals
        res_var = float(np.var(res))
        var_w = float(np.var(window))
        g = var_w / (var_w + res_var + eps)
        if g < 0.0:
            g = 0.0
        elif g > 1.0:
            g = 1.0

        # Lag reduction via trust-gated forward prediction and residual-aware mixing
        est_now = np.polyval(coeffs, t_end)
        est_pred = np.polyval(coeffs, t_end + window_size)
        s_norm = abs(slope) / (sigma + eps)
        r_end = abs(window[-1] - est_now) / (sigma + eps)
        alpha_base = np.clip(0.05 + 0.18 * np.tanh(0.6 * s_norm) + 0.10 * max(0.0, r_end - 1.0), 0.0, 0.5)
        alpha = np.clip(alpha_base * (0.5 + 0.5 * g), 0.0, 0.6)
        y_cand = (1.0 - alpha) * est_now + alpha * est_pred

        if prev is None:
            y[i] = y_cand
            prev = y[i]
            prev_sign = 0 if abs(slope) < eps else (1 if slope > 0 else -1)
            prev_slope = slope
            continue

        # Slope-based hysteresis with persistence to suppress weak sign changes
        slope_thresh = 3.0 * np.sqrt(res_var + eps) / (window_size + eps)
        cur_sign = 0 if abs(slope) < eps else (1 if slope > 0 else -1)
        if cur_sign != 0 and cur_sign != prev_sign and abs(slope) < (slope_thresh + k_hys * sigma / (window_size + eps)):
            flip_cnt += 1
            if flip_cnt < 2:
                y_cand = prev
                slope = 0.0
                cur_sign = prev_sign
            else:
                flip_cnt = 0
        else:
            flip_cnt = 0

        # Adaptive step with momentum and capping (trust-weighted cap)
        max_step = k_step * sigma * (0.8 + 0.6 * g)
        delta_raw = y_cand - prev
        delta = g * delta_raw + (1.0 - g) * np.clip(prev_slope, -max_step, max_step) * 0.5
        if delta > max_step:
            delta = max_step
        elif delta < -max_step:
            delta = -max_step

        y[i] = prev + delta
        prev = y[i]
        # Smooth slope memory to reduce chatter (trust-adaptive)
        prev_slope = (0.90 - 0.2 * g) * prev_slope + (0.10 + 0.2 * g) * slope
        prev_sign = 0 if abs(prev_slope) < eps else (1 if prev_slope > 0 else -1)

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
