# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-Stationary Time Series

This algorithm implements a sliding window approach to filter volatile, non-stationary
time series data while minimizing noise and preserving signal dynamics.
"""
import numpy as np
from scipy import signal
from collections import deque
import heapq
from collections import defaultdict


class SlidingMedian:
    """
    Sliding window median using two heaps with lazy deletions.
    Supports O(log W) insert/remove and O(1) median query.
    """

    def __init__(self, window_size):
        self.W = window_size
        # Max-heap for lower half (store as negatives)
        self.lo = []  # elements as (-value, index)
        # Min-heap for upper half
        self.hi = []  # elements as (value, index)
        # Map of indices pending removal
        self.delayed = defaultdict(int)
        # Sizes of valid elements in heaps
        self.lo_size = 0
        self.hi_size = 0

    def _prune(self, heap):
        # Remove elements marked for deletion from top of the heap
        while heap:
            val, idx = heap[0]
            # Convert from negative value for lo heap
            key_idx = idx
            if self.delayed.get(key_idx, 0) > 0:
                heapq.heappop(heap)
                self.delayed[key_idx] -= 1
                if self.delayed[key_idx] == 0:
                    del self.delayed[key_idx]
            else:
                break

    def _balance(self):
        # Ensure size property: lo_size >= hi_size and difference <= 1
        if self.lo_size > self.hi_size + 1:
            val, idx = heapq.heappop(self.lo)
            heapq.heappush(self.hi, (-val, idx))
            self.lo_size -= 1
            self.hi_size += 1
            self._prune(self.lo)
        elif self.lo_size < self.hi_size:
            val, idx = heapq.heappop(self.hi)
            heapq.heappush(self.lo, (-val, idx))
            self.hi_size -= 1
            self.lo_size += 1
            self._prune(self.hi)

    def add(self, value, idx):
        if not self.lo or value <= -self.lo[0][0]:
            heapq.heappush(self.lo, (-float(value), idx))
            self.lo_size += 1
        else:
            heapq.heappush(self.hi, (float(value), idx))
            self.hi_size += 1
        self._balance()

    def remove(self, value, idx):
        # Lazily mark the element for removal. Determine which heap it belongs to.
        if self.lo and value <= -self.lo[0][0]:
            self.lo_size -= 1
        else:
            self.hi_size -= 1
        self.delayed[idx] += 1

        # Clean up top elements if they are marked
        self._prune(self.lo)
        self._prune(self.hi)
        self._balance()

    def median(self):
        if self.W % 2 == 1:
            return -self.lo[0][0]
        else:
            return (-self.lo[0][0] + self.hi[0][0]) / 2.0


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using sliding window approach.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    n = len(x)
    if n < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    output_length = n - window_size + 1
    y = np.zeros(output_length, dtype=float)

    # Sliding median filter (robust to outliers and non-Gaussian noise)
    sm = SlidingMedian(window_size)
    # Initialize with first window
    for idx in range(window_size):
        sm.add(x[idx], idx)
    y[0] = sm.median()

    # Slide the window
    for i in range(1, output_length):
        add_idx = i + window_size - 1
        rem_idx = i - 1
        sm.add(x[add_idx], add_idx)
        sm.remove(x[rem_idx], rem_idx)
        y[i] = sm.median()

    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced, low-latency trend-preserving filter using an adaptive alpha-beta (g-h) scheme
    with robust residual clipping. This is causal, minimizes phase lag, and dampens
    spurious slope reversals while tracking genuine trends.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Effective horizon controlling responsiveness (smaller -> faster)

    Returns:
        y: Filtered output signal of length len(x) - window_size + 1 (aligned as before)
    """
    n = len(x)
    if n < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Full-length causal pass, then align to previous convention by dropping first window_size-1
    y_full = np.zeros(n, dtype=float)
    W = float(window_size)

    # Base gains derived from W; clipped for stability/responsiveness trade-off
    base_alpha = 2.0 / (W + 1.0)
    base_beta = 2.0 * base_alpha * base_alpha
    base_alpha = float(np.clip(base_alpha, 0.05, 0.6))
    base_beta = float(np.clip(base_beta, 0.01, 0.8 * base_alpha))

    # Robust residual scale via EWMA of |r|
    s = 0.0
    s_decay = float(np.exp(-2.0 / W))  # half-life ~ W/2 samples
    kappa = 2.5  # Huber-like clipping threshold multiplier

    # Initialize level and slope using a quick causal estimate from the first window
    t = np.arange(window_size, dtype=float)
    x0 = x[:window_size].astype(float)
    t_mean = (window_size - 1) / 2.0
    x_mean = float(np.mean(x0))
    denom = float(np.sum((t - t_mean) ** 2))
    slope0 = float(np.dot(t - t_mean, x0 - x_mean) / denom) if denom > 0 else 0.0
    level = float(x0[-1])
    velocity = float(slope0)

    # Process causally from index window_size-1 onward
    for k_idx in range(window_size - 1, n):
        z = float(x[k_idx])

        # One-step prediction and residual
        x_pred = level + velocity
        r = z - x_pred

        # Update robust scale
        s = s_decay * s + (1.0 - s_decay) * abs(r)
        thr = kappa * max(s, 1e-8)

        # Huber clipping
        if r > thr:
            r = thr
        elif r < -thr:
            r = -thr

        # Adaptive gains: increase when residual is large relative to threshold
        mag = abs(r) / (thr + 1e-12)
        adapt = 0.5 * mag
        alpha = float(np.clip(base_alpha * (1.0 + adapt), 0.05, 0.95))
        beta = float(np.clip(base_beta * (1.0 + 0.5 * adapt), 0.005, 0.9 * alpha))

        # Update state
        level = x_pred + alpha * r
        velocity = (velocity + beta * r) * (1.0 - 0.02 * base_alpha)  # mild damping reduces false reversals

        y_full[k_idx] = level

    # Backfill initial samples for continuity
    y_full[: window_size - 1] = y_full[window_size - 1]

    # Match previous output length/alignment: causal delay of window_size-1 samples
    return y_full[window_size - 1 :]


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