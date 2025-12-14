# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-StationARY Time Series

This implementation uses different strategies:
- adaptive_filter: sliding window median via two-heaps with lazy deletion (robust to outliers)
- enhanced_filter_with_trend_preservation: windowed local linear regression using prefix sums,
  predicting the last sample of each window to preserve local trends in a causal manner.
"""
import numpy as np
import heapq


class DualHeap:
    """
    Maintain two heaps to compute running median over a sliding window in O(log W).
    Uses lazy deletion to handle removals of elements no longer in the window.
    """
    def __init__(self):
        self.small = []  # max-heap (store negatives)
        self.large = []  # min-heap
        self.delayed = {}  # value -> count of deletions
        self.small_size = 0  # effective sizes excluding delayed
        self.large_size = 0

    def _prune(self, heap):
        # Remove top elements that are marked for deletion
        while heap:
            num = -heap[0] if heap is self.small else heap[0]
            cnt = self.delayed.get(num, 0)
            if cnt:
                heapq.heappop(heap)
                if cnt == 1:
                    del self.delayed[num]
                else:
                    self.delayed[num] = cnt - 1
            else:
                break

    def _balance(self):
        # Ensure size invariant: small_size >= large_size and at most by 1
        if self.small_size > self.large_size + 1:
            # move top of small to large
            val = -heapq.heappop(self.small)
            self.small_size -= 1
            heapq.heappush(self.large, val)
            self.large_size += 1
            self._prune(self.small)
        elif self.small_size < self.large_size:
            # move top of large to small
            val = heapq.heappop(self.large)
            self.large_size -= 1
            heapq.heappush(self.small, -val)
            self.small_size += 1
            self._prune(self.large)

    def add(self, num):
        if not self.small or num <= -self.small[0]:
            heapq.heappush(self.small, -num)
            self.small_size += 1
        else:
            heapq.heappush(self.large, num)
            self.large_size += 1
        self._balance()

    def remove(self, num):
        # Lazy delete; decide which heap's size to decrement based on current tops
        if self.small and num <= -self.small[0]:
            self.small_size -= 1
            self.delayed[num] = self.delayed.get(num, 0) + 1
            self._prune(self.small)
        else:
            self.large_size -= 1
            self.delayed[num] = self.delayed.get(num, 0) + 1
            self._prune(self.large)
        self._balance()

    def median(self, window_size):
        if window_size % 2 == 1:
            return float(-self.small[0])
        else:
            return (float(-self.small[0]) + float(self.large[0])) / 2.0


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing using a robust sliding window median filter.

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < window_size:
        raise ValueError(f"Input signal length ({n}) must be >= window_size ({window_size})")

    output_length = n - window_size + 1
    y = np.zeros(output_length, dtype=float)

    if window_size == 1:
        return x.copy()

    dh = DualHeap()
    # Initialize with first window
    for i in range(window_size):
        dh.add(x[i])
    y[0] = dh.median(window_size)

    # Slide window
    for i in range(1, output_length):
        outgoing = x[i - 1]
        incoming = x[i + window_size - 1]
        dh.remove(outgoing)
        dh.add(incoming)
        y[i] = dh.median(window_size)

    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced version with trend preservation using windowed local linear regression (OLS),
    followed by an adaptive alpha-beta smoother with velocity deadband. This combination:
    - Preserves local trends (OLS prediction at causal boundary)
    - Minimizes lag (predictive alpha-beta update)
    - Reduces spurious reversals via a small velocity deadband
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    W = int(window_size)
    if n < W:
        raise ValueError(f"Input signal length ({n}) must be >= window_size ({W})")

    output_length = n - W + 1
    y = np.zeros(output_length, dtype=float)

    if W == 1:
        return x.copy()

    # Precompute constants for t = 0..W-1
    S_t = W * (W - 1) / 2.0
    S_tt = (W - 1) * W * (2 * W - 1) / 6.0
    denom = W * S_tt - S_t * S_t
    if denom == 0:
        for i in range(output_length):
            y[i] = np.mean(x[i:i + W])
        return y

    # Prefix sums for fast computation of S_y and S_ty per window
    P_y = np.zeros(n + 1, dtype=float)
    P_y[1:] = np.cumsum(x)
    indices = np.arange(n, dtype=float)
    P_wy = np.zeros(n + 1, dtype=float)
    P_wy[1:] = np.cumsum(indices * x)

    # Alpha-beta smoother state and parameters
    x_hat = None
    v_hat = 0.0
    s_e = 1e-6  # robust innovation scale (EMA of |e|)
    alpha_low, alpha_high = 0.25, 0.85
    lam = 0.05  # EMA factor for |e|

    Wm1 = W - 1.0
    for s in range(output_length):
        # OLS over window: fit y = a + b*t, t in [0..W-1]
        S_y = P_y[s + W] - P_y[s]
        S_ty = (P_wy[s + W] - P_wy[s]) - s * S_y
        b = (W * S_ty - S_t * S_y) / denom
        a = (S_y - b * S_t) / W
        meas = a + b * Wm1  # causal boundary prediction (measurement for smoother)

        if x_hat is None:
            # Initialize state using first measurement and local slope
            x_hat = meas
            v_hat = b
            y[s] = x_hat
            # Seed scale with local variability proxy
            s_e = 0.1 * (abs(meas) + 1e-3)
            continue

        # Predict
        x_pred = x_hat + v_hat
        e = meas - x_pred  # innovation

        # Robust adaptive gain based on normalized innovation
        s_e = (1.0 - lam) * s_e + lam * abs(e)
        r = abs(e) / (s_e + 1e-8)
        alpha = alpha_low if r < 1.0 else alpha_high
        beta = max(0.01, 0.06 * alpha)

        # Update velocity with deadband to suppress micro-reversals
        v_hat = v_hat + beta * e
        v_thresh = 0.5 * s_e  # small deadband proportional to noise scale
        if abs(v_hat) < v_thresh:
            v_hat = 0.0

        # Update position
        x_hat = x_pred + alpha * e
        y[s] = x_hat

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