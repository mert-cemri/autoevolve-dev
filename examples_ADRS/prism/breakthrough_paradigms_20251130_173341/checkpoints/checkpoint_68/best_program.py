GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.

    Args:
        gpu_num: Number of GPUs
        models: List of models to place

    Returns:
        A placement of models to GPUs
    """
    GPU = GPU_MEM_SIZE

    def try_place(T):
        # Greedy best-fit using T-weighted capacity with memory constraint
        rem = [GPU] * gpu_num
        wr = [0.0] * gpu_num
        slack = [T * GPU] * gpu_num  # slack = T*rem - wr, must remain >= 0
        placement = {i: [] for i in range(gpu_num)}
        order = sorted(models, key=lambda m: (m.req_rate / m.slo + T * m.model_size, m.model_size), reverse=True)
        for m in order:
            a = m.req_rate / m.slo
            b = m.model_size
            best = -1
            best_slack_after = float('inf')
            best_self = float('inf')
            for i in range(gpu_num):
                # avoid zero denominator by requiring positive remaining memory
                if b < rem[i] and a + T * b <= slack[i]:
                    s_after = slack[i] - (a + T * b)
                    denom = rem[i] - b
                    cand_self = (wr[i] + a) / denom if denom > 0 else float('inf')
                    if (s_after < best_slack_after) or (s_after == best_slack_after and cand_self < best_self) or (s_after == best_slack_after and cand_self == best_self and rem[i] > (rem[best] if best != -1 else -1)):
                        best = i
                        best_slack_after = s_after
                        best_self = cand_self
            if best == -1:
                return False, None
            placement[best].append(m)
            rem[best] -= b
            wr[best] += a
            slack[best] -= (a + T * b)
        return True, placement

    if not models:
        return {i: [] for i in range(gpu_num)}

    # Find an upper bound T that is feasible (monotonic in T)
    T = 1e-6
    ok = False
    best = None
    for _ in range(40):
        ok, pl = try_place(T)
        if ok:
            best = pl
            break
        T *= 2.0

    if not ok:
        # Fallback: memory-only best-fit decreasing if KVPR-constrained placement fails
        rem = [GPU] * gpu_num
        placement = {i: [] for i in range(gpu_num)}
        for m in sorted(models, key=lambda x: x.model_size, reverse=True):
            idx = -1
            most = -1
            for i in range(gpu_num):
                if m.model_size <= rem[i] and rem[i] > most:
                    idx = i
                    most = rem[i]
            if idx == -1:
                raise ValueError("Unable to place models within memory constraints.")
            placement[idx].append(m)
            rem[idx] -= m.model_size
        return placement

    # Binary search the minimal feasible T and return the corresponding placement
    lo, hi = 0.0, T
    for _ in range(25):
        mid = (lo + hi) / 2.0
        ok, pl = try_place(mid)
        if ok:
            hi = mid
            best = pl
        else:
            lo = mid
    return best

# EVOLVE-BLOCK-END


if __name__ == "__main__":
    # Test the algorithm

    from evaluator import generate_test_gpu_models
    from evaluator import calculate_kvcache_pressure
    from evaluator import safe_float
    import numpy as np

    test_cases = generate_test_gpu_models()
    all_kvpr = []
    for i, (gpu_num, gpu_models) in enumerate(test_cases):

        results = compute_model_placement(gpu_num, gpu_models)
        max_kvpr = calculate_kvcache_pressure(results)
        all_kvpr.append(safe_float(max_kvpr))

    avg_kvpr = np.mean(all_kvpr)
    if avg_kvpr != 0:
        avg_kvpr = 1.0 / avg_kvpr


    print(f"Max KVPR: {avg_kvpr:.3f}")
