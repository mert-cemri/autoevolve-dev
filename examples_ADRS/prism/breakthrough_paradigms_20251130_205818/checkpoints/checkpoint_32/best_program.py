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
    # Precompute loads (w = req_rate/slo) and sizes, and quick feasibility checks
    models = list(models)
    items = []
    total_size = 0.0
    for m in models:
        if m.model_size > GPU_MEM_SIZE:
            raise ValueError(f"Model of size {m.model_size} GB exceeds single-GPU memory {GPU_MEM_SIZE} GB")
        w = m.req_rate / m.slo
        s = m.model_size
        items.append((m, w, s))
        total_size += s
    if total_size > gpu_num * GPU_MEM_SIZE:
        raise ValueError("Total model sizes exceed total GPU memory")

    EPS = 1e-12

    # Try to place all models under a target max-KVPR T using slack-based greedy
    def place_with_T(T):
        F = [GPU_MEM_SIZE] * gpu_num  # remaining memory
        W = [0.0] * gpu_num           # accumulated load sum(req_rate/slo)
        placement = {i: [] for i in range(gpu_num)}
        # Place most demanding (w + T*s) first
        for m, w, s in sorted(items, key=lambda x: x[1] + T * x[2], reverse=True):
            best = -1
            best_slack = float('inf')
            for i in range(gpu_num):
                if s <= F[i]:
                    # Slack after placement: T*(F_i - s) - (W_i + w) must be >= 0
                    slack = T * (F[i] - s) - (W[i] + w)
                    if slack >= -EPS and (slack < best_slack - EPS or (abs(slack - best_slack) <= EPS and F[i] > (F[best] if best != -1 else -1))):
                        best, best_slack = i, slack
            if best == -1:
                return None
            placement[best].append(m)
            W[best] += w
            F[best] -= s
        return placement

    # Find an upper bound for T then binary search for near-optimal placement
    total_free = gpu_num * GPU_MEM_SIZE - total_size
    total_w = sum(w for _, w, _ in items)
    L = (total_free > 0) and (total_w / total_free) or 0.0
    U = max(1.0, L)
    plU = place_with_T(U)
    while plU is None and U < 1e12:
        U *= 2.0
        plU = place_with_T(U)
    if plU is None:
        raise ValueError("Unable to place models within GPU memory constraints")

    best_pl = None
    for _ in range(32):
        M = (L + U) / 2.0
        pl = place_with_T(M)
        if pl is None:
            L = M
        else:
            U = M
            best_pl = pl
    return best_pl if best_pl is not None else plU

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
