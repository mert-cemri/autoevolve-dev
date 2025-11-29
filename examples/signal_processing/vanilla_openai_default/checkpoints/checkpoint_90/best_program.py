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
    Trend-preserving, low-lag filter using robust weighted linear regression,
    slope-momentum with hysteresis, lag/acceleration compensation, and SNR-adaptive smoothing.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    n = len(x)
    output_length = n - window_size + 1
    y = np.zeros(output_length)

    # Exponentially-decaying base weights (recent samples emphasized)
    w = np.exp(np.linspace(-2.0, 0.0, window_size))
    w = w / w.sum()

    t = np.arange(window_size, dtype=float)

    prev_b = 0.0
    prev_P = 1.0
    for i in range(output_length):
        window = x[i : i + window_size]

        # Initial weighted linear fit
        mean_t = float(np.dot(w, t))
        dt = t - mean_t
        xm = float(np.dot(w, window))
        var_t = float(np.dot(w, dt * dt)) + 1e-12
        cov = float(np.dot(w, dt * (window - xm)))
        b0 = cov / var_t
        a0 = xm - b0 * mean_t

        # Robust reweight (one IRLS step) to reduce outlier influence
        r = window - (a0 + b0 * t)
        rstd = np.sqrt(float(np.dot(w, r * r)) + 1e-12)
        c = 2.5 * rstd + 1e-12
        wr = 1.0 / (1.0 + (r / c) ** 2)  # Huber-like
        weff = w * wr
        weff = weff / (weff.sum() + 1e-12)

        mean_t2 = float(np.dot(weff, t))
        dt2 = t - mean_t2
        xm2 = float(np.dot(weff, window))
        var_t2 = float(np.dot(weff, dt2 * dt2)) + 1e-12
        cov2 = float(np.dot(weff, dt2 * (window - xm2)))
        b_raw = cov2 / var_t2
        a = xm2 - b_raw * mean_t2

        # Slope estimation with momentum and uncertainty (Kalman blend) + hysteresis and limiting
        b_m = 0.8 * prev_b + 0.2 * b_raw
        preds = a + b_m * t
        r2 = window - preds
        rstd2 = np.sqrt(float(np.dot(weff, r2 * r2)) + 1e-12)
        rmad = 1.4826 * (np.median(np.abs(r2 - np.median(r2))) + 1e-12)
        scale = max(rstd2, rmad)
        slope_se = scale / np.sqrt(var_t2)

        # 1D Kalman update on slope to reduce jitter while retaining responsiveness
        R = max(slope_se * slope_se, 1e-12)
        Q = 0.25 * R + 1e-6  # modest process noise, adaptive to residual scale
        P_pred = prev_P + Q
        K = P_pred / (P_pred + R)
        b_kf = prev_b + float(K * (b_raw - prev_b))
        P_new = (1.0 - K) * P_pred

        # Uncertainty-aware reversal hysteresis and deadband
        b_h = b_kf
        if i > 0 and np.sign(b_kf) != np.sign(prev_b) and abs(b_kf) < 2.5 * slope_se:
            b_h = 0.6 * prev_b + 0.4 * b_kf
        if abs(b_h) < 0.5 * slope_se:
            b_h = 0.9 * prev_b

        # Limit abrupt slope changes based on uncertainty
        max_delta = 3.0 * slope_se
        b = prev_b + float(np.clip(b_h - prev_b, -max_delta, max_delta))
        prev_P = P_new

        # Predict to current time (lag compensation) + SNR-gated acceleration
        L = (window_size - 1) - mean_t2
        accel = b - prev_b
        D = float(np.clip(L, 0.0, 2.0))
        snr_est = (abs(b) * np.sqrt(var_t2)) / (scale + 1e-12)
        g = float(np.clip((snr_est - 1.0) / 3.0, 0.0, 1.0))  # enable accel only with decent SNR
        yi = xm2 + b * L + 0.5 * accel * D * g

        # SNR- and uncertainty-adaptive smoothing (less lag when confident)
        if i == 0:
            y[i] = yi
        else:
            alpha = float(np.clip((1.0 / (1.0 + snr_est)) * (1.0 / (1.0 + np.sqrt(prev_P))), 0.05, 0.85))
            y[i] = alpha * y[i - 1] + (1.0 - alpha) * yi

        prev_b = b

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
