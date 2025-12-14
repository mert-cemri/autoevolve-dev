# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This implementation uses robust statistics and local weighted regression:
- Basic filter: rolling median via stride-based window view (robust to outliers).
- Enhanced filter: precomputed weighted local linear regression kernel applied with convolution
  to preserve local trends while smoothing noise.
"""
import numpy as np
from scipy import signal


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

    # Robust rolling median using stride-based sliding window view
    x = np.asarray(x)
    windows = np.lib.stride_tricks.sliding_window_view(x, window_shape=window_size)
    y = np.median(windows, axis=-1)
    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced version with trend preservation using robust local linear regression
    and adaptive median blending to suppress false reversals while minimizing lag.
    Adds:
    - Per-sample predictive de-lag using local slope with robust clipping.
    - Lightweight directional hysteresis to penalize noise-induced reversals.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x)
    # Light robust prefilter to suppress isolated spikes with minimal latency
    xf = signal.medfilt(x, kernel_size=3)

    # Local linear regression with smooth end-focused triweight kernel and ridge
    t = np.linspace(0.0, 1.0, window_size)
    u = 1.0 - t
    weights = (1.0 - (u * u)) ** 3
    weights[weights < 0] = 0.0
    weights = weights / np.sum(weights)

    X = np.column_stack([np.ones(window_size), t])
    WX = weights[:, None] * X
    lam = 1e-3
    S = X.T @ WX + lam * np.eye(2)
    M = np.linalg.pinv(S) @ WX.T  # 2 x W

    # Slight forward prediction to offset causal smoothing lag
    t_pred = 1.03
    h = np.array([1.0, t_pred]) @ M  # prediction kernel
    y_reg = signal.convolve(xf, h[::-1], mode="valid")

    # Robust median path for false-reversal suppression
    windows = np.lib.stride_tricks.sliding_window_view(xf, window_shape=window_size)
    y_med = np.median(windows, axis=-1)

    # Adaptive blending based on local SNR (slope vs. robust noise scale)
    h_slope = np.array([0.0, 1.0]) @ M
    slope_est = signal.convolve(xf, h_slope[::-1], mode="valid")
    mad = 1.4826 * np.median(np.abs(windows - y_med[:, None]), axis=-1)
    eps = 1e-8
    snr = np.abs(slope_est) / (mad + eps)
    alpha = 0.2 + 0.7 * (1.0 / (1.0 + np.exp(-(snr - 1.0))))  # in [0.2, 0.9]

    # Base blend + adaptive Kalman smoothing for reduced lag and reversals
    y = alpha * y_reg + (1.0 - alpha) * y_med

    # Lightweight adaptive Kalman smoother (position-velocity) blended for lower lag and fewer reversals
    n = xf.size
    Rm = (np.median(mad) + eps) ** 2
    sigma_a2 = 0.1 * Rm
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = sigma_a2 * np.array([[1.0/3.0, 0.5], [0.5, 1.0]])
    H = np.array([[1.0, 0.0]])
    xhat = np.array([xf[0], 0.0])
    P = np.diag([Rm, Rm])
    y_kf = np.empty(n)
    for i in range(n):
        # predict
        xhat = F @ xhat
        P = F @ P @ F.T + Q
        # update
        z = xf[i]
        S_inn = (H @ P @ H.T)[0, 0] + Rm
        K = (P @ H.T).flatten() / (S_inn + eps)
        innov = z - (H @ xhat)[0]
        xhat = xhat + K * innov
        KH = np.outer(K, H)
        P = (np.eye(2) - KH) @ P
        y_kf[i] = xhat[0]
    y_kf_valid = y_kf[window_size - 1:]
    w_kf = 0.15 + 0.5 * (1.0 / (1.0 + snr))  # low SNR -> favor Kalman
    y = (1.0 - w_kf) * y + w_kf * y_kf_valid

    # Predictive de-lag: one-step forward extrapolation moderated by SNR and robustly clipped
    gamma = 0.33 * (snr / (1.0 + snr))  # in [0, ~0.33)
    step = slope_est / max(1, window_size - 1)  # per-sample step ~ 1/(W-1)
    tau = 2.2 * mad + eps
    y = y + gamma * np.clip(step, -tau, tau)

    # Directional hysteresis to penalize spurious slope sign flips under low confidence
    if y.size > 1:
        y_out = y.copy()
        prev_sign = 0
        for i in range(1, y_out.size):
            g = y_out[i] - y_out[i - 1]
            s = 0 if abs(g) < eps else (1 if g > 0 else -1)
            if prev_sign != 0 and s != 0 and s != prev_sign and abs(g) < 3.0 * mad[i]:
                # lock direction briefly under uncertainty
                y_out[i] = 0.85 * y_out[i - 1] + 0.15 * y_out[i]
                s = prev_sign
            prev_sign = s
        # SNR-gated one-pass EMA to reduce micro-reversals with minimal added lag
        y_smooth = y_out.copy()
        prev = y_smooth[0]
        for i in range(1, y_smooth.size):
            b = 0.70 + 0.2 * (snr[i] / (1.0 + snr[i]))  # low SNR -> more smoothing, high SNR -> less
            y_smooth[i] = b * y_smooth[i] + (1.0 - b) * prev
            prev = y_smooth[i]
        y = y_smooth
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