# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
import heapq


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using a sliding window median filter.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    n = len(x)
    out_len = n - window_size + 1
    y = np.zeros(out_len, dtype=float)

    # Two-heaps median maintenance with lazy deletion
    lower = []  # max-heap (store as (-value, index))
    upper = []  # min-heap (store as (value, index))
    remove_lower = {}  # indices to lazily delete from lower
    remove_upper = {}  # indices to lazily delete from upper
    lower_size = 0  # valid counts
    upper_size = 0

    def prune(heap, remove_map, is_lower):
        while heap:
            val, idx = heap[0]
            key = idx
            if remove_map.get(key, 0) > 0:
                heapq.heappop(heap)
                remove_map[key] -= 1
                if remove_map[key] == 0:
                    del remove_map[key]
            else:
                break

    def rebalance():
        nonlocal lower_size, upper_size
        # Ensure size property: lower can have at most 1 more than upper
        if lower_size > upper_size + 1:
            val, idx = heapq.heappop(lower)
            val = -val
            heapq.heappush(upper, (val, idx))
            lower_size -= 1
            upper_size += 1
            prune(lower, remove_lower, True)
        elif upper_size > lower_size:
            val, idx = heapq.heappop(upper)
            heapq.heappush(lower, (-val, idx))
            upper_size -= 1
            lower_size += 1
            prune(upper, remove_upper, False)

    def add(val, idx):
        nonlocal lower_size, upper_size
        if not lower or val <= -lower[0][0]:
            heapq.heappush(lower, (-val, idx))
            lower_size += 1
        else:
            heapq.heappush(upper, (val, idx))
            upper_size += 1
        rebalance()

    def remove(val, idx):
        nonlocal lower_size, upper_size
        # Decide which heap it belongs to based on current median
        if lower and val <= -lower[0][0]:
            remove_lower[idx] = remove_lower.get(idx, 0) + 1
            lower_size -= 1
            if lower and -lower[0][0] == val and lower[0][1] == idx:
                prune(lower, remove_lower, True)
        else:
            remove_upper[idx] = remove_upper.get(idx, 0) + 1
            upper_size -= 1
            if upper and upper[0][0] == val and upper[0][1] == idx:
                prune(upper, remove_upper, False)
        rebalance()

    def get_median():
        prune(lower, remove_lower, True)
        prune(upper, remove_upper, False)
        if window_size % 2 == 1:
            return float(-lower[0][0])
        else:
            return float((-lower[0][0] + upper[0][0]) / 2.0)

    # Initialize with first window
    for idx in range(window_size):
        add(x[idx], idx)
    y[0] = get_median()

    # Slide window
    for i in range(window_size, n):
        add(x[i], i)
        remove(x[i - window_size], i - window_size)
        y[i - window_size + 1] = get_median()

    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Trend-preserving, low-lag causal filter using endpoint Savitzky-Golay (quadratic)
    plus adaptive hysteresis to suppress noise-induced reversals while remaining responsive.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    x = np.asarray(x, dtype=float)
    W = int(window_size)

    # Build endpoint SG kernels (order=2) for value and slope at t=W-1 (causal)
    t = np.arange(W, dtype=float)
    A = np.vstack([np.ones(W), t, t * t]).T  # W x 3
    ATA = A.T @ A
    pinvATA = np.linalg.pinv(ATA)
    e_pos = np.array([1.0, W - 1.0, (W - 1.0) ** 2], dtype=float)
    e_slope = np.array([0.0, 1.0, 2.0 * (W - 1.0)], dtype=float)
    coeff_val = A @ (pinvATA @ e_pos)    # length W
    coeff_slope = A @ (pinvATA @ e_slope)

    # Base SG estimates (value and slope). Use stride windows if available for speed.
    try:
        windows = np.lib.stride_tricks.sliding_window_view(x, W)
        y_base = windows @ coeff_val
        s_base = windows @ coeff_slope
    except Exception:
        y_base = np.convolve(x, coeff_val[::-1], mode="valid")
        s_base = np.convolve(x, coeff_slope[::-1], mode="valid")

    # Blend SG with median for robustness; then adaptive lead compensation
    try:
        med = adaptive_filter(x, W)
        y_base = 0.7 * y_base + 0.3 * med
    except Exception:
        pass
    slope_sig = np.abs(s_base) / (1e-12 + (1.4826 * np.median(np.abs(np.diff(y_base))) if y_base.size > 1 else 0.0))
    lead = 0.15 + 0.18 * np.tanh(0.5 * (slope_sig - 1.0))
    y_pred = y_base + lead * s_base

    # Robust noise scale from first differences
    dx = np.diff(x)
    tau = 1.4826 * np.median(np.abs(dx)) if dx.size else 0.0
    tau = max(tau, 1e-9)

    # Adaptive smoothing with reversal hysteresis and momentum for fewer slope flips
    n = y_pred.shape[0]
    y = np.empty_like(y_pred)
    y[0] = y_pred[0]
    vel = 0.0
    cooldown = 0

    for k in range(1, n):
        pred = y[k - 1] + vel
        res = y_pred[k] - pred
        if abs(res) < 0.60 * tau:
            res = 0.0
        r = abs(res) / (tau + 1e-12)

        # Adaptive alpha-beta gains: aggressive on significant changes, conservative in noise
        if r > 4.0:
            alpha, beta = 0.90, 0.30
        elif r > 2.0:
            alpha, beta = 0.75, 0.22
        elif r > 1.0:
            alpha, beta = 0.50, 0.15
        else:
            alpha, beta = 0.25, 0.08

        # Hysteresis and cooldown to suppress noise-induced reversals
        sgn_res = 0.0 if res == 0.0 else (1.0 if res > 0.0 else -1.0)
        sgn_vel = 0.0 if vel == 0.0 else (1.0 if vel > 0.0 else -1.0)
        if sgn_res != 0.0 and sgn_res != sgn_vel and abs(res) < 2.5 * tau:
            alpha *= 0.3
            beta *= 0.3
            cooldown = 3
        elif cooldown > 0:
            alpha *= 0.6
            beta *= 0.6
            cooldown -= 1

        # Update state with lead-compensated measurement
        y[k] = pred + alpha * res
        vel = 0.85 * vel + beta * res
        if abs(vel) < 0.80 * tau:
            vel *= 0.5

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