# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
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
    Savitzky–Golay smoothing with derivative-based predictive compensation.
    Uses SG to preserve local polynomial structure, computes the first derivative
    to reduce lag via small causal prediction, and applies a robust step limiter
    to suppress noise-induced reversals.
    Output length = len(x) - window_size + 1 by cropping with delay = window_size - 1.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    N = len(x)
    n_out = N - window_size + 1

    # Choose SG parameters: odd window_length <= N and polyorder < window_length
    wl = window_size if (window_size % 2 == 1) else window_size + 1
    if wl > N:
        wl = N if (N % 2 == 1) else N - 1
    wl = max(3, wl)
    polyorder = 3 if wl >= 5 else 2
    if polyorder >= wl:
        polyorder = wl - 1

    # Global SG smoothing and derivative (edge-safe with mode='interp')
    y_smooth = savgol_filter(x, window_length=wl, polyorder=polyorder, mode='interp')
    y_deriv = savgol_filter(x, window_length=wl, polyorder=polyorder, deriv=1, delta=1.0, mode='interp')

    # Predictive gain (can be tuned or adapted; conservative start)
    gamma = 0.5
    k = 1.8  # step limiter scale in [1.0, 3.0]

    # Crop with causal alignment
    delay = window_size - 1
    start = delay
    end = delay + n_out

    y = np.zeros(n_out, dtype=float)
    prev = None
    prev_step = 0.0

    for j, i in enumerate(range(start, end)):
        # Derivative-based one-step prediction to reduce lag
        y_pred = y_smooth[i] + gamma * y_deriv[i]

        if j == 0:
            y[j] = y_pred
            prev = y[j]
            prev_step = 0.0
            continue

        # Robust local scale from trailing raw window
        a = i - window_size + 1
        b = i + 1
        win = x[a:b]
        med = np.median(win)
        mad = np.median(np.abs(win - med)) + 1e-8
        local_std = 1.4826 * mad
        max_step = k * local_std

        # Step limiting to avoid noise-induced jumps and false reversals
        step = np.clip(y_pred - prev, -max_step, max_step)
        if step * prev_step < 0 and abs(step) < 0.75 * max_step:
            step *= 0.5  # hysteresis: damp weak direction flips

        y_curr = prev + step
        y[j] = y_curr
        prev_step = y_curr - prev
        prev = y_curr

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
