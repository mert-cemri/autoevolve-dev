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
    Enhanced adaptive, predictive, and robust causal filter.

    Uses a sliding window to estimate robust local scale (MAD), then applies a
    momentum-aided one-step predictor with adaptive gain. This reduces lag,
    suppresses noise-induced reversals, and preserves genuine trends.

    Improvements:
    - Robust winsorization of the newest sample and window to suppress spikes.
    - Adaptive momentum based on slope consistency and SNR to cut lag without overshoot.
    - Innovation deadzone and consistency-aware gain damping to reduce false reversals.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    output_length = len(x) - window_size + 1
    y = np.zeros(output_length, dtype=float)

    # Parameters for adaptive gain and reversal control
    eps = 1e-9
    alpha_min, alpha_max = 0.05, 0.70   # allow higher responsiveness when evidence is strong
    k = 0.25                             # sensitivity of gain to normalized innovation
    base_momentum = 0.60                 # baseline momentum
    gamma = 1.2                          # stronger reversal guard (in robust-sigma)

    y_prev, y_prev2 = None, None

    # Initialization: causal end-weighted average for the first point
    init_w = np.linspace(1.0, 2.0, window_size)
    init_w /= init_w.sum()

    for i in range(output_length):
        w = x[i : i + window_size]
        last = w[-1]

        # Robust local scale using MAD (resistant to transients)
        med = np.median(w)
        mad = np.median(np.abs(w - med))
        scale = 1.4826 * mad + eps  # approx robust sigma

        # Winsorize newest sample and window to limit impact of spikes
        cap = 3.0 * scale
        last_c = float(np.clip(last, med - cap, med + cap))
        w_clip = np.clip(w, med - cap, med + cap)

        if y_prev is None:
            # Robust, end-weighted init to reduce startup overshoot
            y_curr = float(np.dot(w_clip, init_w))
        else:
            # Predictive step: continue recent velocity with adaptive momentum
            vel = 0.0 if y_prev2 is None else (y_prev - y_prev2)

            # Robust slope estimate from recent clipped diffs
            m = 5 if window_size >= 6 else max(1, window_size - 1)
            diffs = np.diff(w_clip[-(m + 1):]) if m > 0 else np.array([])
            slope_win = 0.0 if diffs.size == 0 else float(np.median(diffs))

            # Consistency and SNR for adaptive momentum
            consistent = (vel == 0.0) or (np.sign(vel) == np.sign(slope_win))
            snr = float(np.clip(abs(slope_win) / scale, 0.0, 2.0))

            if consistent:
                momentum_eff = min(0.90, base_momentum + 0.20 * (snr / 2.0))
            else:
                momentum_eff = max(0.35, base_momentum - 0.25 * (snr / 2.0))

            y_pred = y_prev + momentum_eff * vel

            # Innovation with deadzone to suppress jitter
            innov = float(last_c - y_pred)
            if abs(innov) < 0.15 * scale:
                innov = 0.0

            # Adaptive gain: larger when innovation dominates local noise
            r = abs(innov) / scale
            alpha = np.clip(alpha_min + k * r, alpha_min, alpha_max)

            # Consistency-aware gain damping to avoid false reversals
            if not consistent:
                alpha *= 0.6

            # Reversal guard: damp updates that would flip trend on small evidence
            if y_prev2 is not None:
                if vel != 0.0 and np.sign(vel) * np.sign(innov) < 0 and abs(innov) < gamma * scale:
                    alpha *= 0.2

            y_curr = y_pred + alpha * innov

        y[i] = y_curr
        y_prev2, y_prev = y_prev, y_curr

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
