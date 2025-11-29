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
    Enhanced causal filter using an adaptive constant-velocity Kalman model with:
    - Robust innovation clipping to suppress outlier-driven flips
    - Slope hysteresis/deadband to reduce micro-reversals
    - Step-capped predictive output to limit chatter while preserving trend
    Output is aligned to the last sample in each window (length = len(x) - window_size + 1).
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    n = len(x)
    # State: [level, slope]
    m = float(x[0]); v = 0.0
    P00 = 1.0; P01 = 0.0; P10 = 0.0; P11 = 1.0

    # Adaptive noise parameters
    r2 = max(np.var(x[:min(n, window_size)]) * 0.05, 1e-6)  # measurement noise
    s2 = 0.0                                                # innovation power
    lam = 0.90
    lam_r = 0.95
    q_floor = r2 * 0.02 + 1e-6
    q_scale = 0.30

    # Robustness/anti-chatter controls
    k_innov = 2.0  # stronger clipping on innovation to suppress outliers
    k_step = 2.5   # lower base cap; dynamic boost when confidence is high

    y_full = np.empty(n, dtype=float)
    prev_v = 0.0
    y_prev = m
    flip_cnt = 0

    for k in range(n):
        z = float(x[k])

        # Predict
        m_pred = m + v
        v_pred = v

        q = q_floor + q_scale * s2
        # Predict covariance (F = [[1,1],[0,1]], Q from white-acceleration)
        P00p = P00 + P01 + P10 + P11 + 0.25 * q
        P01p = P01 + P11 + 0.50 * q
        P10p = P10 + P11 + 0.50 * q
        P11p = P11 + 1.00 * q

        # Innovation (robustly clipped)
        e_raw = z - m_pred
        S = P00p + r2 + 1e-12
        std_innov = np.sqrt(S)
        e = np.clip(e_raw, -k_innov * std_innov, k_innov * std_innov)

        K0 = P00p / S
        K1 = P10p / S

        # Update state
        m = m_pred + K0 * e
        v_cand = v_pred + K1 * e

        # Update covariance
        P00 = (1.0 - K0) * P00p
        P01 = (1.0 - K0) * P01p
        P10 = P10p - K1 * P00p
        P11 = P11p - K1 * P01p

        # False reversal penalty with hysteresis + persistence
        sig_v = np.sqrt(P11 + r2 + 1e-12)
        h = 1.5 * np.sqrt(P11 + 1e-12) + 0.5 * std_innov
        sign_prev = 0 if prev_v == 0.0 else np.sign(prev_v)
        sign_cand = 0 if abs(v_cand) < 1e-12 else np.sign(v_cand)
        if sign_cand != 0 and sign_cand != sign_prev and abs(v_cand) < h:
            flip_cnt += 1
            need = 1 + (1 if abs(v_cand) < 0.6 * sig_v else 0)
            if flip_cnt < need:
                v = 0.8 * prev_v + 0.2 * v_cand
                sign_cand = sign_prev
            else:
                v = v_cand
        else:
            flip_cnt = 0
            v = v_cand

        # Additional deadband to reduce micro-flips when slope uncertainty is high
        if abs(v) < 0.3 * sig_v:
            v = 0.7 * prev_v + 0.3 * v

        # Adaptive noise updates (use clipped innovation)
        s2 = lam * s2 + (1.0 - lam) * (e * e)
        r2 = max(lam_r * r2 + (1.0 - lam_r) * (e * e), 1e-6)

        # Adaptive look-ahead to reduce lag when slope is confident
        ahead_k = np.clip(0.12 + 0.48 * np.tanh(0.6 * (abs(v) / sig_v)), 0.12, 0.60)
        y_cand = m + ahead_k * v

        # Output step-capping to suppress noise-induced chatter while tracking trends
        adapt_k = k_step + 1.2 * np.tanh(0.8 * (abs(v) / (sig_v + 1e-12)))
        max_step = adapt_k * (std_innov + 0.2 * sig_v)
        delta = y_cand - y_prev
        if delta > max_step:
            delta = max_step
        elif delta < -max_step:
            delta = -max_step
        y_new = y_prev + delta
        y_full[k] = y_new

        # Prepare for next step
        y_prev = y_new
        prev_v = v

    start = window_size - 1
    return y_full[start:]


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
