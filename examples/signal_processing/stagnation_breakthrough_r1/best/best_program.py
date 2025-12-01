# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
# Removed unused imports to reduce overhead
from scipy.signal import savgol_filter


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
    Savitzky–Golay smoothing + derivative hysteresis with causal alignment.

    - Global SG smooth preserves local polynomial structure (low phase distortion).
    - SG derivative drives a Schmitt-trigger with confirmation to avoid false reversals.
    - Trend-gated blending with a short-window SG improves responsiveness on real moves.
    - Zero-order hold during unconfirmed flips suppresses micro-reversals.
    - Returns causal-aligned endpoint series: filtered_full[window_size-1:].
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    n = len(x)
    W = window_size

    # Determine SG window lengths (odd) with caps and robust fallbacks
    wl = window_size if (window_size % 2 == 1) else window_size + 1
    wl = min(wl, 51)
    if wl > n:
        wl = n if (n % 2 == 1) else n - 1
    wl = max(3, wl)
    poly = 2
    if wl <= poly:
        poly = max(1, wl - 1)

    wl_short = max(5, wl // 2)
    if wl_short % 2 == 0:
        wl_short += 1
    if wl_short > n:
        wl_short = n if (n % 2 == 1) else n - 1
    wl_short = max(3, min(wl_short, wl - 2 if wl >= 5 else wl))
    poly_s = min(2, wl_short - 1)

    # Full-signal SG smoothing and derivative
    y_sg_full = savgol_filter(x, window_length=wl, polyorder=poly, mode='interp')
    d_sg_full = savgol_filter(x, window_length=wl, polyorder=poly, deriv=1, delta=1.0, mode='interp')
    y_sg_short = savgol_filter(x, window_length=wl_short, polyorder=poly_s, mode='interp')

    # Robust noise estimate from MAD of first differences
    dx = np.diff(x)
    if dx.size == 0:
        return np.array([])  # degenerate case
    mad = np.median(np.abs(dx - np.median(dx))) + 1e-12
    sigma = 1.4826 * mad
    thr_low = 0.5 * sigma
    thr_high = 1.5 * sigma
    m_confirm = max(1, W // 8)

    # Derivative hysteresis with confirmation
    y_full = np.zeros(n, dtype=float)
    prev_sign = 0
    init_slice = d_sg_full[: min(n, wl)]
    init_med = float(np.median(init_slice)) if init_slice.size > 0 else 0.0
    if init_med > thr_high:
        prev_sign = 1
    elif init_med < -thr_high:
        prev_sign = -1
    else:
        prev_sign = 0

    conf_target = 0  # candidate new sign
    conf_count = 0
    y_prev = y_sg_full[0]
    y_prev_prev = y_prev

    for i in range(n):
        di = float(d_sg_full[i])

        # Detect strong crossing beyond high threshold
        s_cross = 1 if di > thr_high else (-1 if di < -thr_high else 0)
        if s_cross != 0 and s_cross != prev_sign:
            if conf_target != s_cross:
                conf_target = s_cross
                conf_count = 0

        # Require m_confirm consecutive samples beyond low threshold in the candidate direction
        if conf_target != 0:
            if (np.sign(di) == conf_target) and (abs(di) > thr_low):
                conf_count += 1
                if conf_count >= m_confirm:
                    prev_sign = conf_target
                    conf_target = 0
                    conf_count = 0
            else:
                conf_count = 0

        # If a flip is not yet confirmed, hold output (ZOH) to suppress micro-reversals
        if conf_target != 0 and s_cross != 0 and s_cross != prev_sign:
            y_cand = y_prev
        else:
            # Blend full and short SG based on derivative magnitude (more weight to short when strong trend)
            if thr_high > thr_low:
                strength = (abs(di) - thr_low) / (thr_high - thr_low + 1e-12)
                strength = float(np.clip(strength, 0.0, 1.0))
            else:
                strength = 0.0
            w_short = 0.6 * strength
            y_cand = (1.0 - w_short) * y_sg_full[i] + w_short * y_sg_short[i]

        # Optional small causal median filter to remove tiny oscillations
        if i >= 2:
            y_out = float(np.median((y_prev_prev, y_prev, y_cand)))
        elif i == 1:
            y_out = float(np.median((y_prev, y_cand, y_cand)))
        else:
            y_out = float(y_cand)

        y_full[i] = y_out
        y_prev_prev, y_prev = y_prev, y_out

    # Causal-aligned endpoint series
    return y_full[W - 1 :]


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
