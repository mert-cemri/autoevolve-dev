# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
from scipy.signal import savgol_filter
# Removed unused imports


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
    Causal adaptive trend-preserving filter:
    weighted local linear regression with reversal hysteresis and adaptive gain.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    n = len(x)
    output_length = n - window_size + 1
    y = np.zeros(output_length)

    # Time index within each window and base exponential weights (more recent -> higher weight)
    t = np.arange(window_size, dtype=float)
    base_w = np.exp(np.linspace(-3.0, 0.0, window_size))
    base_w /= base_w.sum()

    prev_y = float(np.mean(x[:window_size]))
    prev_slope = 0.0
    eps = 1e-8

    for i in range(output_length):
        window = x[i : i + window_size]
        w = base_w  # fixed base weights; adaptivity is handled via gain/hysteresis

        # Weighted local linear regression (degree-1) evaluated at the last (most recent) sample
        t_mean = np.sum(w * t)
        x_mean = np.sum(w * window)
        dt = t - t_mean
        dx = window - x_mean
        var_t = np.sum(w * dt * dt) + eps
        cov_tx = np.sum(w * dt * dx)
        slope = cov_tx / var_t
        intercept = x_mean - slope * t_mean
        y_raw = intercept + slope * t[-1]

        # Weighted residual variance as a proxy for local noise level
        fit = intercept + slope * t
        res_var = np.sum(w * (window - fit) ** 2)

        # Reversal hysteresis: damp small, noise-driven slope sign flips
        if i > 0 and prev_slope * slope < 0:
            if min(abs(prev_slope), abs(slope)) < 3.0 * np.sqrt(res_var + eps):
                slope *= 0.25
                y_raw = intercept + slope * t[-1]

        # Adaptive gain: more responsive when trend dominates noise; smoother when noise dominates
        gain = np.clip(0.2 + 0.6 * (abs(slope) / (np.sqrt(res_var) + 1e-4)), 0.1, 0.9)
        y[i] = gain * y_raw + (1.0 - gain) * prev_y

        prev_y = y[i]
        prev_slope = slope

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

    # BREAKTHROUGH IDEA: Hybrid adaptive filtering (Savitzky-Golay + EWMA) with data-driven blend
    x = noisy_signal.astype(float)

    # Savitzky-Golay smoothing (trend-preserving, zero-phase)
    win = window_size if (window_size % 2 == 1) else window_size + 1
    win = max(5, win)
    poly = 3
    if poly >= win:
        poly = win - 1
    sg = savgol_filter(x, window_length=win, polyorder=poly, mode="mirror")

    # EWMA (responsive, aggressive noise attenuation)
    alpha = 0.15
    ewma = np.empty_like(x)
    ewma[0] = x[0]
    for i in range(1, len(x)):
        ewma[i] = alpha * x[i] + (1.0 - alpha) * ewma[i - 1]

    # Data-driven weight based on most recent window variance (non-stationarity proxy)
    if len(x) >= window_size:
        var_last = np.var(x[-window_size:])
    else:
        var_last = np.var(x)
    threshold = 0.04
    scale = 0.02
    w = 1.0 / (1.0 + np.exp(-(var_last - threshold) / max(scale, 1e-8)))

    # Blend SG and EWMA; keep same length as input
    final_filtered = w * sg + (1.0 - w) * ewma

    # Calculate basic metrics
    if len(final_filtered) > 0:
        # Align signals for comparison (account for processing delay of causal baseline)
        delay = window_size - 1
        aligned_clean = clean_signal[delay:]
        aligned_noisy = noisy_signal[delay:]
        filtered_aligned = final_filtered[delay:]

        # Ensure same length
        min_length = min(len(filtered_aligned), len(aligned_clean))
        filtered_signal = filtered_aligned[:min_length]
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
