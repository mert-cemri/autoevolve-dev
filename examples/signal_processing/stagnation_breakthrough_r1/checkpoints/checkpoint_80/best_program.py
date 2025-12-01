# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
# Removed unused imports to reduce overhead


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
    Causal adaptive polynomial projection with dual-scale blending and derivative hysteresis.

    - Predicts the window endpoint using quadratic regression to reduce lag.
    - Blends linear and quadratic projections based on curvature-to-noise ratio.
    - Adds Schmitt-trigger hysteresis on endpoint slope to penalize false reversals.
    - Uses adaptive EMA gain based on noise level and slope magnitude.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    W = window_size
    n_out = len(x) - W + 1
    y = np.zeros(n_out)

    # Precompute index powers and moments
    t = np.arange(W, dtype=float)
    t2 = t * t
    S0 = float(W)
    S1 = float(t.sum())
    S2 = float((t2).sum())
    S3 = float((t2 * t).sum())
    S4 = float((t2 * t2).sum())

    # Matrices for quadratic regression (constant across windows)
    XtX = np.array([[S0, S1, S2],
                    [S1, S2, S3],
                    [S2, S3, S4]], dtype=float)
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)

    # For linear regression (constant across windows)
    Sx = S1
    Sxx = S2
    denom_lin = W * Sxx - Sx * Sx
    if abs(denom_lin) < 1e-12:
        denom_lin = 1e-12

    # Centered sum of squares for slope standard error
    tc = t - t.mean()
    Sxx_centered = float((tc * tc).sum())
    if Sxx_centered < 1e-12:
        Sxx_centered = 1e-12

    t_end = W - 1.0
    prev_b = 0.0  # previous accepted slope value
    rev_conf = 0
    eps = 1e-12

    for i in range(n_out):
        w = x[i : i + W]
        Sy = float(w.sum())
        Sty = float(np.dot(t, w))
        St2y = float(np.dot(t2, w))

        # Linear fit (fast, stable)
        b1 = (W * Sty - Sx * Sy) / denom_lin
        a1 = (Sy - b1 * Sx) / W
        y_lin_end = a1 + b1 * t_end

        # Quadratic fit (captures curvature, low-phase delay)
        XTy = np.array([Sy, Sty, St2y], dtype=float)
        c = XtX_inv.dot(XTy)
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
        y_quad_end = c0 + c1 * t_end + c2 * (t_end ** 2)

        # Residuals from quadratic model for noise estimation
        res = w - (c0 + c1 * t + c2 * t2)
        var_w = float(np.var(w)) + 1e-12
        var_res = float(np.var(res))
        sigma = np.sqrt(var_res + 1e-12)

        # Endpoint slope estimate and hysteresis thresholds
        b_ep = c1 + 2.0 * c2 * t_end  # derivative at endpoint
        se_b = sigma / np.sqrt(Sxx_centered)  # slope standard error proxy
        tau_low = 0.8 * se_b
        tau_high = 1.6 * se_b
        diff_std = float(np.std(np.diff(w)) + 1e-12)

        # Curvature-based blending (multi-scale)
        kappa = abs(c2) * (t_end ** 2)
        k_noise = sigma + 1e-12
        gamma = np.clip(kappa / (kappa + k_noise), 0.0, 1.0)  # weight for quadratic
        y_est = (1.0 - gamma) * y_lin_end + gamma * y_quad_end

        # Adaptive noise metric
        noise_ratio = var_res / var_w

        # Noise-adaptive EWMA on slope (reduces spurious flips)
        gamma = float(np.clip(0.6 + 0.3 * noise_ratio, 0.4, 0.95))
        b_new = gamma * prev_b + (1.0 - gamma) * b_ep

        # Hysteresis with confirmation to avoid noise-induced reversals
        if np.sign(b_new) != np.sign(prev_b):
            if abs(b_ep) < tau_high:
                rev_conf += 1
                b_new = 0.4 * prev_b
            else:
                rev_conf = 2  # strong evidence
            if rev_conf < 2:
                b_new = 0.4 * prev_b
            else:
                rev_conf = 0
        else:
            rev_conf = 0

        # Flatten tiny slopes to reduce micro reversals
        if abs(b_new) < 0.3 * tau_low:
            b_new = 0.0

        # Limit slope step to avoid jitter
        max_step = 2.0 * diff_std
        b_new = prev_b + np.clip(b_new - prev_b, -max_step, max_step)

        prev_b = b_new

        # Adaptive gain: faster on confident trends, slower when noisy/flat
        slope_factor = abs(b_new) / (abs(b_new) + tau_high + eps)
        alpha = float(np.clip(0.8 - 0.6 * noise_ratio + 0.4 * slope_factor, 0.15, 0.95))

        # Predict-update scheme with innovation clipping to cut lag while smoothing
        if i > 0:
            y_pred = y[i - 1] + b_new
            k_innov = 2.0 * diff_std
            innov = np.clip(y_est - y_pred, -k_innov, k_innov)
            y[i] = y_pred + alpha * innov
        else:
            y[i] = y_est

        # Causal median-of-3 post-filter to suppress spikes and false reversals
        if i > 1:
            y[i] = float(np.median((y[i-2], y[i-1], y[i])))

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
