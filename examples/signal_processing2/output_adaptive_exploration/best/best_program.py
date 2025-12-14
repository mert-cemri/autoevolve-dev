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
    W = int(window_size)
    if len(x) < W:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({W})")
    if W == 1:
        return x.copy()

    # Efficient moving average via cumulative sum (vectorized, O(n))
    c = np.cumsum(np.insert(x, 0, 0.0))
    y = (c[W:] - c[:-W]) / W
    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Local linear regression with SNR-adaptive slope smoothing, predictive lead,
    and hysteretic deadband to reduce lag and suppress noise-induced reversals (causal, O(n)).
    """
    x = np.asarray(x, dtype=float)
    W = int(window_size)
    if len(x) < W:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({W})")
    n = len(x)
    out_len = n - W + 1
    y = np.zeros(out_len, dtype=float)
    if W == 1:
        return x.copy()

    # Precompute constants for indices 0..W-1
    idx = np.arange(W, dtype=float)
    sum_x = idx.sum()
    sum_x2 = (idx * idx).sum()
    xbar = sum_x / W
    denom = sum_x2 - sum_x * xbar  # W * var(idx)

    # Precompute higher-order moments and quadratic LS inverse for fixed W
    sum_x3 = (idx ** 3).sum()
    sum_x4 = (idx ** 4).sum()
    M = np.array([[W, sum_x, sum_x2],
                  [sum_x, sum_x2, sum_x3],
                  [sum_x2, sum_x3, sum_x4]], dtype=float)
    M_inv = np.linalg.inv(M)

    # Rolling sums
    window = x[:W]
    sum_y = float(window.sum())
    sum_xy = float((idx * window).sum())
    sum_y2 = float((window * window).sum())
    sum_yt2 = float(((idx * idx) * window).sum())

    t_eval = W - 1
    lead_base = 0.45  # slightly smaller base lead to reduce overshoot/false reversals
    y_prev = None
    s_prev = 0.0
    delta_prev = 0.0

    for i in range(out_len):
        # Quadratic local regression (fixed design) and end-slope estimate
        ybar = sum_y / W
        a0, a1, a2 = M_inv @ np.array([sum_y, sum_xy, sum_yt2])
        slope = a1 + 2.0 * a2 * t_eval

        # Window variance (noise proxy)
        var = max(sum_y2 / W - ybar * ybar, 0.0)
        sigma = np.sqrt(var + 1e-12)
        # SNR-adaptive slope smoothing (responsive when SNR high, cautious when low)
        snr = abs(slope) / (sigma + 1e-12)
        a = 0.15 + 0.55 * (snr / (1.0 + snr))  # a ∈ [0.15, 0.70]
        s = (1.0 - a) * s_prev + a * slope

        # Adaptive predictive lead: moderate to counteract delay without instability
        lead_i = lead_base + min(1.5, 0.5 * abs(s))
        # Predict slightly ahead using quadratic model for better curvature tracking
        yhat = a0 + a1 * (t_eval + lead_i) + a2 * (t_eval + lead_i) ** 2

        # Variance-based soft deadband with slope-adaptive scaling
        eps_raw = 0.9 * sigma  # slightly stronger jitter threshold to suppress whipsaws
        eps = eps_raw / (1.0 + 2.5 * abs(s))  # shrink threshold more when trend is strong

        if y_prev is None:
            y[i] = yhat
        else:
            delta = yhat - y_prev
            # Hysteresis: ignore small opposite moves to avoid false reversals
            if np.sign(delta) != np.sign(delta_prev) and abs(delta) < 2.2 * eps_raw:
                y[i] = y_prev
            elif abs(delta) <= eps:
                y[i] = y_prev
            else:
                # Soft-deadband with momentum boost for sustained trends and capped step
                step = abs(delta) - eps
                if np.sign(delta) == np.sign(delta_prev):
                    step *= 1.20
                # Cap step to avoid overshoot and noise-induced reversals
                step = min(step, 2.0 * sigma)
                y[i] = y_prev + np.sign(delta) * step

        delta_prev = y[i] - (y_prev if y_prev is not None else y[i])
        y_prev = y[i]
        s_prev = s

        if i < out_len - 1:
            # Roll window
            out_val = x[i]
            in_val = x[i + W]
            last_old = x[i + W - 1]
            old_sum_y = sum_y
            old_sum_xy = sum_xy
            sum_xy = sum_xy - (old_sum_y - out_val) + (W - 1) * in_val
            sum_y = old_sum_y - out_val + in_val
            sum_y2 = sum_y2 - out_val * out_val + in_val * in_val
            # Update quadratic cross-moment sum_yt2 in O(1)
            sum_yt2 = (
                sum_yt2
                - 2.0 * old_sum_xy
                + old_sum_y
                - out_val
                - ((W - 2) ** 2) * last_old
                + ((W - 1) ** 2) * in_val
            )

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