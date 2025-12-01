# EVOLVE-BLOCK-START
"""
Real-Time Adaptive Signal Processing Algorithm for Non-StationARY Time Series

This algorithm implements robust and trend-preserving filters using sliding window
median and endpoint-local polynomial regression (LOESS-style) respectively.
"""
import numpy as np
# removed unused scipy import
from collections import deque
import heapq


def adaptive_filter(x, window_size=20):
    """
    Adaptive signal processing algorithm using sliding window approach (robust median).

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (W samples)

    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    class SlidingMedian:
        def __init__(self, k):
            self.k = k
            self.low = []   # max-heap (store negatives)
            self.high = []  # min-heap
            self.del_low = {}
            self.del_high = {}
            self.low_size = 0
            self.high_size = 0

        def _prune(self, heap, del_map, is_low):
            while heap:
                val = -heap[0] if is_low else heap[0]
                if del_map.get(val, 0):
                    heapq.heappop(heap)
                    del_map[val] -= 1
                    if del_map[val] == 0:
                        del del_map[val]
                else:
                    break

        def _rebalance(self):
            # Ensure size invariant: low_size >= high_size and difference <= 1
            self._prune(self.low, self.del_low, True)
            self._prune(self.high, self.del_high, False)
            while self.low_size > self.high_size + 1:
                self._prune(self.low, self.del_low, True)
                val = -heapq.heappop(self.low)
                self.low_size -= 1
                heapq.heappush(self.high, val)
                self.high_size += 1
                self._prune(self.low, self.del_low, True)
                self._prune(self.high, self.del_high, False)
            while self.low_size < self.high_size:
                self._prune(self.high, self.del_high, False)
                val = heapq.heappop(self.high)
                self.high_size -= 1
                heapq.heappush(self.low, -val)
                self.low_size += 1
                self._prune(self.low, self.del_low, True)
                self._prune(self.high, self.del_high, False)

        def add(self, num):
            if not self.low or num <= -self.low[0]:
                heapq.heappush(self.low, -num)
                self.low_size += 1
            else:
                heapq.heappush(self.high, num)
                self.high_size += 1
            self._rebalance()

            # Final prune to ensure tops are valid
            self._prune(self.low, self.del_low, True)
            self._prune(self.high, self.del_high, False)

        def remove(self, num):
            if self.low and num <= -self.low[0]:
                self.del_low[num] = self.del_low.get(num, 0) + 1
                self.low_size -= 1
                if self.low and num == -self.low[0]:
                    self._prune(self.low, self.del_low, True)
            else:
                self.del_high[num] = self.del_high.get(num, 0) + 1
                self.high_size -= 1
                if self.high and num == self.high[0]:
                    self._prune(self.high, self.del_high, False)
            self._rebalance()

        def median(self):
            self._prune(self.low, self.del_low, True)
            self._prune(self.high, self.del_high, False)
            if self.k % 2 == 1:
                return float(-self.low[0])
            else:
                return (-self.low[0] + self.high[0]) / 2.0

    output_length = n - window_size + 1
    y = np.zeros(output_length, dtype=float)
    sm = SlidingMedian(window_size)

    # Initialize first window
    for idx in range(window_size):
        sm.add(x[idx])
    y[0] = sm.median()

    # Slide window
    for i in range(1, output_length):
        sm.add(x[i + window_size - 1])
        sm.remove(x[i - 1])
        y[i] = sm.median()

    return y


def enhanced_filter_with_trend_preservation(x, window_size=20):
    """
    Enhanced version with trend preservation using endpoint-local polynomial regression (LOESS-style).

    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window

    Returns:
        y: Filtered output signal
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Precompute convolution kernel for endpoint evaluation using weighted least squares
    degree = min(2, max(0, window_size - 1))
    u = np.linspace(0.0, 1.0, window_size)
    # Tricube weights focusing on recent samples (u close to 1)
    r = 1.0 - u
    w = (1.0 - np.abs(r) ** 3) ** 3
    # Ensure numerical stability
    w = np.clip(w, 1e-8, None)

    # Design matrix for polynomial of given degree
    X = np.vstack([u ** d for d in range(degree + 1)]).T  # shape (W, degree+1)
    # Weighted normal equations
    WX = w[:, None] * X
    XtWX = X.T @ WX
    XtW = X.T * w

    # Use pseudo-inverse for numerical stability
    XtWX_inv = np.linalg.pinv(XtWX)
    M = XtWX_inv @ XtW  # shape (degree+1, W)

    # Evaluation at the window endpoint u=1.0
    v = np.array([1.0 ** d for d in range(degree + 1)], dtype=float)  # shape (degree+1,)
    kernel = v @ M  # shape (W,)

    # Apply kernel across sliding windows
    output_length = n - window_size + 1
    y = np.zeros(output_length, dtype=float)
    for i in range(output_length):
        wseg = x[i : i + window_size]
        y[i] = kernel @ wseg

    return y


def adaptive_alpha_beta_filter(x, window_size=20, dt=1.0):
    """
    Causal adaptive alpha-beta (Kalman-like) filter with multi-criteria tuning.
    - Predictive update for low lag
    - Robust, local scale estimates (MAD) for innovations and first-difference noise
    - Trend-strength gated gains to speed strong moves and slow noise
    - Hysteresis and acceleration limiting to cut false reversals
    Returns y with length = len(x) - window_size + 1 to match alignment.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Base gains and bounds
    alpha0, beta0 = 0.22, 0.07
    a_min, a_max = 0.02, 0.9
    b_min, b_max = 0.005, 0.4

    # Initialize state with a local linear fit to reduce startup lag
    W0 = min(n, max(5, window_size))
    t0 = np.arange(W0, dtype=float) * dt
    y0 = x[:W0]
    tm, ym = t0.mean(), y0.mean()
    den = ((t0 - tm) ** 2).sum() + 1e-12
    v = float(((t0 - tm) * (y0 - ym)).sum() / den)  # initial slope
    xhat = float(x[0])

    # Histories for robust scales
    res_hist = deque(maxlen=window_size)
    dif_hist = deque(maxlen=window_size)
    y_full = np.zeros(n, dtype=float)
    out_prev = None
    # Multi-scale slope trackers and jerk smoothing
    s1 = 0.0  # fast EMA of slope
    s2 = 0.0  # slow EMA of slope
    dv_prev = 0.0

    for i in range(n):
        # Robust 3-point median prefilter to suppress spikes without lag
        if i >= 2:
            m = float(np.median(x[i-2:i+1]))
        elif i == 1:
            m = float(np.median(x[:2]))
        else:
            m = float(x[0])

        # Predict and innovation
        x_pred = xhat + v * dt
        resid = m - x_pred

        # Update local difference history
        if i > 0:
            dif_hist.append(float(x[i] - x[i - 1]))

        # Robust innovation scale via MAD
        res_hist.append(float(resid))
        if len(res_hist) >= 5:
            arr = np.fromiter(res_hist, dtype=float)
            med = np.median(arr)
            mad = np.median(np.abs(arr - med)) + 1e-9
            sigma = 1.4826 * mad
        else:
            sigma = (np.std(x[: i + 1]) + 1e-9) if i > 1 else 1.0

        # Robust local noise scale from first differences
        if len(dif_hist) >= 5:
            d = np.fromiter(dif_hist, dtype=float)
            dmed = np.median(d)
            dmad = np.median(np.abs(d - dmed)) / 0.6745 + 1e-12
            s_d = dmad
        else:
            s_d = sigma

        z = abs(resid) / (sigma + 1e-12)

        # Multi-scale trend confidence from fast/slow slope EMAs
        if i > 0:
            dcur = (x[i] - x[i - 1]) / max(dt, 1e-9)
            s1 += 0.35 * (dcur - s1)  # fast
            s2 += 0.08 * (dcur - s2)  # slow
        trend_mag = abs(s1) / (s_d + 1e-12)
        conf_sign = 1.0 if s1 * s2 > 0 else 0.0
        conf = conf_sign * (trend_mag / (1.0 + trend_mag))

        # Adaptive gains: combine innovation gating, trend-strength, and trend confidence
        g_z = 0.5 + 0.5 * np.tanh(0.9 * (z - 1.0))
        snr = abs(v) * dt / (0.8 * s_d + 1e-9)
        g_snr = 0.45 + 0.55 * np.tanh(0.8 * (snr - 1.0))
        g_trend = 0.8 + 0.4 * conf
        alpha = np.clip(alpha0 * g_z * g_snr * g_trend, a_min, a_max)
        beta = np.clip(beta0 * g_z * g_snr * g_trend, b_min, b_max)

        # Hysteresis: penalize small, noise-driven reversals
        if v * resid < 0 and z < 2.5 and abs(v) * dt < 2.0 * s_d:
            alpha *= 0.25
            beta *= 0.25

        # Additional stickiness against immediate slope sign flip (gated by confidence)
        dv_candidate = (beta / dt) * resid
        if v != 0.0 and np.sign(v) != np.sign(v + dv_candidate) and (z < 2.2 and conf < 0.5):
            beta *= 0.2
            alpha *= 0.7
            dv_candidate = (beta / dt) * resid

        # Update with damping and acceleration cap (+ jerk smoothing)
        xhat = x_pred + alpha * resid
        # Adaptive velocity damping: stronger when innovation is small to suppress jitter
        damp = 0.01 + 0.10 / (1.0 + z * z)
        v *= (1.0 - damp)
        dv_max = 2.5 * s_d / max(dt, 1e-9)
        dv = float(np.clip(dv_candidate, -dv_max, dv_max))
        dv = 0.7 * dv_prev + 0.3 * dv
        dv_prev = dv
        v += dv

        # Output smoothing with adaptive phase lead to reduce lag during sustained trends
        lead = float(np.clip(0.15 * conf * z / (1.0 + z), 0.0, 0.35))
        y_base = xhat + lead * v * dt
        if out_prev is None:
            y_out = y_base
        else:
            snr2 = abs(v) * dt / (2.0 * s_d + 1e-12)
            lam = np.clip(snr2 / (1.0 + snr2), 0.25, 1.0)
            y_out = lam * y_base + (1.0 - lam) * out_prev
        y_full[i] = y_out
        out_prev = y_out

    # Match sliding-window interface (causal delay compensation in evaluator)
    delay = window_size - 1
    return y_full[delay:]


def process_signal(input_signal, window_size=20, algorithm_type="akf"):
    """
    Main signal processing function that applies the selected algorithm.

    Args:
        input_signal: Input time series data
        window_size: Window size for processing
        algorithm_type: Type of algorithm to use ("basic", "enhanced", or "akf")

    Returns:
        Filtered signal
    """
    if algorithm_type == "enhanced":
        return enhanced_filter_with_trend_preservation(input_signal, window_size)
    elif algorithm_type == "basic":
        return adaptive_filter(input_signal, window_size)
    else:
        return adaptive_alpha_beta_filter(input_signal, window_size)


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
    filtered_signal = process_signal(noisy_signal, window_size, "akf")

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