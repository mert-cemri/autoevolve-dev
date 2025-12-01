# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
from scipy.signal import medfilt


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
    Causal robust two-state Kalman filter (level + slope) with adaptive process
    noise from local variance and measurement gating against outliers.
    Returns output aligned to len(x) - window_size + 1 by starting after warm-up.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    N = len(x)
    W = int(window_size)

    # 1) Light median prefilter to suppress impulsive spikes
    med_k = 3 if N >= 3 else 1
    x_med = medfilt(x, kernel_size=med_k)

    # 2) Rolling variance via cumulative sums (trailing window)
    def rolling_var(sig, W):
        c1 = np.cumsum(sig, dtype=float)
        c2 = np.cumsum(sig * sig, dtype=float)
        sumW = c1[W - 1:] - np.concatenate(([0.0], c1[:-W]))
        sumW2 = c2[W - 1:] - np.concatenate(([0.0], c2[:-W]))
        meanW = sumW / W
        varW = np.maximum(sumW2 / W - meanW * meanW, 1e-12)
        out = np.empty(N, dtype=float)
        out[: W - 1] = varW[0]
        out[W - 1 :] = varW
        return out

    local_var = rolling_var(x_med, W)
    global_var = float(np.var(x_med) + 1e-12)

    # Estimate measurement noise variance from residual between raw and median-filtered
    residual = x - x_med
    noise_var_local = rolling_var(residual, W)
    R_series = np.maximum(noise_var_local, 1e-6)

    # 3) Two-state (level, trend) Kalman filter
    F = np.array([[1.0, 1.0],
                  [0.0, 1.0]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)  # 1x2
    I2 = np.eye(2, dtype=float)

    # Initialization from first window mean; conservative covariance
    s = np.array([[float(np.mean(x[:W]))],
                  [0.0]], dtype=float)        # state column vector (2x1)
    P = np.diag([1e2, 1e1]).astype(float)

    # Adaptive process noise scaling
    q_base = 1e-3
    gate_k = 3.5

    out_len = N - W + 1
    y = np.zeros(out_len, dtype=float)

    for t in range(N):
        # Adapt Q to local variability
        scale = max(local_var[t] / global_var, 1e-3)
        q_level = q_base * scale
        q_trend = q_level * 0.01
        Q = np.diag([q_level, q_trend]).astype(float)

        # Predict
        s_pred = F @ s
        P_pred = F @ P @ F.T + Q

        # Measurement update with gating
        z = np.array([[x[t]]], dtype=float)  # 1x1
        R_t = float(R_series[t])
        S = H @ P_pred @ H.T + np.array([[R_t]], dtype=float)  # 1x1
        innov = z - (H @ s_pred)  # 1x1

        # Robust gating to reject outliers that would cause false reversals
        S_scalar = float(S[0, 0])
        if S_scalar <= 1e-12:
            S_scalar = 1e-12
            S[0, 0] = S_scalar
        if abs(float(innov)) > gate_k * np.sqrt(S_scalar):
            # Skip update on outlier: keep predicted state
            s = s_pred
            P = P_pred
        else:
            # Kalman gain using numpy.linalg.inv as required
            S_inv = np.linalg.inv(S)
            K = P_pred @ H.T @ S_inv  # 2x1
            s = s_pred + K @ innov    # 2x1
            P = (I2 - K @ H) @ P_pred
            # Symmetrize and floor to maintain numeric stability
            P = 0.5 * (P + P.T)
            P[0, 0] = max(P[0, 0], 1e-12)
            P[1, 1] = max(P[1, 1], 1e-12)

        # Store level estimate after warm-up to match evaluator alignment
        if t >= W - 1:
            y[t - (W - 1)] = s[0, 0]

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
