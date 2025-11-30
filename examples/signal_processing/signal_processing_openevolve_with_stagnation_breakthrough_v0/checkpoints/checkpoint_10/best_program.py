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
    Enhanced version with end-anchored weighted local polynomial regression (order=2).
    Adds robust gating (MAD-based), IRLS reweighting, slope hysteresis, and adaptive blending
    to minimize false reversals and slope jitter while maintaining low lag.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    output_length = len(x) - window_size + 1
    y = np.zeros(output_length)

    # Precompute time basis and recency weights (causal, end-anchored)
    t = np.arange(window_size, dtype=float)
    t_end = t[-1]
    w_r = np.exp(np.linspace(-3.0, 0.0, window_size))
    w_r /= np.sum(w_r)

    def robust_scale(w):
        m = np.median(w)
        return 1.4826 * np.median(np.abs(w - m)) + 1e-8

    prev_slope = 0.0
    scale = robust_scale(x[:window_size])

    for i in range(output_length):
        window = x[i : i + window_size]
        try:
            # Initial weighted quadratic fit (recency weighted)
            c = np.polyfit(t, window, 2, w=w_r)
            y_fit = np.polyval(c, t)
            # Robust IRLS: Tukey-like biweights based on residuals and MAD
            loc_scale = robust_scale(window - y_fit)
            loc_scale = max(loc_scale, 0.5 * scale)
            u = (window - y_fit) / (2.5 * loc_scale + 1e-12)
            w_b = np.clip(1.0 - u * u, 0.0, 1.0)
            w_b *= w_b
            w = w_r * (0.2 + 0.8 * w_b)  # keep some recency weight even if biweight -> 0
            c = np.polyfit(t, window, 2, w=w)

            y_hat = np.polyval(c, t_end)
            slope_raw = 2.0 * c[0] * t_end + c[1]
        except Exception:
            # Fallback: robust weighted average and zero slope if fit fails
            y_hat = float(np.sum(window * w_r))
            slope_raw = 0.0

        # Slope smoothing and hysteresis to reduce spurious sign flips
        s = 0.7 * prev_slope + 0.3 * slope_raw
        thr = 1.5 * scale / max(1.0, window_size)
        if i > 0 and prev_slope != 0.0 and np.sign(s) != np.sign(prev_slope) and abs(s) < thr:
            s = 0.6 * prev_slope  # suppress weak sign flip
        # Limit slope rate-of-change (prevents jitter)
        s_max_delta = 3.0 * scale / max(1.0, window_size)
        if s > prev_slope + s_max_delta:
            s = prev_slope + s_max_delta
        elif s < prev_slope - s_max_delta:
            s = prev_slope - s_max_delta

        if i == 0:
            y[i] = y_hat
        else:
            continuation = y[i - 1] + s
            # Adaptive blending: more weight on prediction when change >> noise
            dx = window[-1] - window[-2]
            r = abs(dx) / (scale + 1e-12)
            alpha = np.clip(0.25 + 0.55 * (r / (1.0 + r)), 0.25, 0.8)
            # False-reversal penalty: if prediction contradicts trend within noise, downweight it
            if prev_slope != 0.0 and np.sign(y_hat - y[i - 1]) != np.sign(prev_slope) and abs(y_hat - y[i - 1]) < 2.0 * scale:
                alpha *= 0.3
            y[i] = (1.0 - alpha) * continuation + alpha * y_hat

        prev_slope = s
        # Track noise scale slowly to adapt to non-stationarity
        scale = 0.9 * scale + 0.1 * robust_scale(window)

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
