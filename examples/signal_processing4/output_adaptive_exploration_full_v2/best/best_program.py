# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
# Removed unused imports to reduce dependency footprint


def adaptive_filter(x, window_size=20):
    """
    Baseline causal moving average using convolution (valid mode).
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")
    kernel = np.ones(window_size, dtype=float) / window_size
    return np.convolve(x, kernel, mode="valid")


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Causal end-point polynomial smoother with predictive (alpha-beta) update.
    Weighted LS fit evaluated at the window end (low lag), fused with a
    noise-robust mean when slope SNR is low. A false-reversal guard and
    adaptive gains reduce spurious flips while preserving responsiveness.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    W = window_size
    out_len = len(x) - W + 1
    y = np.empty(out_len, dtype=float)

    # Degree selection: quadratic when feasible for better trend capture
    deg = 2 if W >= 5 else (1 if W >= 3 else 0)

    # Weighted LS projection matrix K: coeffs = K @ window
    t = np.arange(W, dtype=float)
    V = np.vander(t, N=deg + 1, increasing=True)
    w = np.exp(np.linspace(-2.0, 0.0, W))  # emphasize recent samples
    Vw = V * w[:, None]
    VtWV = V.T @ Vw
    K = np.linalg.solve(VtWV, Vw.T)  # shape: (deg+1, W)

    # End-point prediction weights at t = W-1
    te = float(W - 1)
    powers = te ** np.arange(deg + 1, dtype=float)
    pred_weights = powers @ K  # shape: (W,)

    # Derivative (slope) weights at end-point for SNR and guards
    if deg >= 1:
        j = np.arange(deg + 1, dtype=float)
        deriv_powers = np.zeros(deg + 1, dtype=float)
        deriv_powers[1:] = j[1:] * te ** (j[1:] - 1.0)
        slope_weights = deriv_powers @ K  # shape: (W,)
    else:
        slope_weights = np.zeros(W, dtype=float)

    # Normalized weights for local mean/variance (scale-invariant)
    wn = w / np.sum(w)
    prev_y = None
    prev_v = 0.0
    prev_m = 0.0
    s_ema = None
    eps = 1e-6

    for i in range(out_len):
        window = x[i : i + W]

        # End-point regression estimate and local slope
        y_end = float(pred_weights @ window)
        m_hat = float(slope_weights @ window)

        # Local noise scale
        mu = float(np.dot(wn, window))
        s = float(np.sqrt(np.dot(wn, (window - mu) ** 2) + eps))
        s_ema = s if s_ema is None else (0.9 * s_ema + 0.1 * s)

        # Clip slope relative to noise to suppress spikes
        m_hat = float(np.clip(m_hat, -3.0 * s, 3.0 * s))
        k = abs(m_hat) / (s + eps)  # slope SNR

        # Measurement fusion: lean to regression when confident, else toward mean
        gamma = float(np.clip((k - 0.6) / 2.0, 0.0, 1.0))
        y_meas = (1.0 - 0.4 * (1.0 - gamma)) * y_end + 0.4 * (1.0 - gamma) * mu

        if prev_y is None:
            y[0] = y_meas
            prev_y = y_meas
            prev_v = m_hat
            prev_m = m_hat
            continue

        # False-reversal guard: damp weak sign flips
        if (prev_v * m_hat < 0) and (k < 1.2):
            y_meas = 0.85 * prev_y + 0.15 * y_meas
            m_hat = 0.7 * prev_v + 0.3 * m_hat

        # Alpha-Beta predictive update (dt=1) with SNR- and noise-adaptive gains
        x_pred = prev_y + prev_v
        resid = y_meas - x_pred
        nr = s / (s_ema + eps)
        scale = 1.0 / np.sqrt(np.clip(nr, 0.5, 3.0))

        alpha = np.clip(0.15 + 0.35 * np.tanh(k - 0.5), 0.05, 0.8) * scale
        beta = np.clip(0.05 + 0.15 * np.tanh(k - 0.5), 0.01, 0.35) * scale

        # If velocity disagrees with slope and confidence is low, damp gains
        if (prev_v * m_hat < 0) and (k < 1.2):
            alpha *= 0.5
            beta *= 0.5

        y_new = x_pred + alpha * resid
        v_new = 0.9 * prev_v + beta * resid

        # Light inertia and step clamp to suppress jitter with minimal added lag
        y_new = 0.95 * y_new + 0.05 * prev_y
        y_new = prev_y + np.clip(y_new - prev_y, -3.0 * s, 3.0 * s)

        y[i] = y_new
        prev_y = y_new
        prev_v = v_new
        prev_m = m_hat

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
