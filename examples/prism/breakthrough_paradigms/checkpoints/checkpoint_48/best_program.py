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
    import math

    if gpu_num <= 0:
        return {}
    if not models:
        return {i: [] for i in range(gpu_num)}

    # Pre-checks and quick infeasibility detection
    for m in models:
        if m.model_size >= GPU_MEM_SIZE or m.model_size <= 0 or m.slo <= 0:
            raise ValueError("Model cannot fit on any GPU or has invalid parameters.")

    total_size = sum(m.model_size for m in models)
    total_load = sum(m.req_rate / m.slo for m in models)
    total_mem = gpu_num * GPU_MEM_SIZE
    if total_size >= total_mem:
        raise ValueError("Total model size exceeds available GPU memory.")

    # Feasibility oracle for a target max-KVPR threshold T.
    # Uses the transformed slack variable P = L - T*R. Placing model with
    # D = w + T*s requires P <= -D and s < R to keep KVPR <= T with positive
    # remaining memory.
    def place_with_threshold(T):
        eps = 1e-12
        placement = {g: [] for g in range(gpu_num)}
        R = [GPU_MEM_SIZE for _ in range(gpu_num)]   # remaining memory
        L = [0.0 for _ in range(gpu_num)]            # accumulated load
        P = [-T * GPU_MEM_SIZE for _ in range(gpu_num)]  # slack: L - T*R

        # Most constraining first (largest D = w + T*s)
        order = sorted(
            models,
            key=lambda m: (m.req_rate / m.slo + T * m.model_size, m.model_size),
            reverse=True
        )

        for m in order:
            w = m.req_rate / m.slo
            s = m.model_size
            D = w + T * s
            best_g = -1
            bestP = -float('inf')
            for g in range(gpu_num):
                if s < R[g] - eps and P[g] <= -D + eps:
                    if P[g] > bestP:  # tightest feasible slack
                        bestP = P[g]
                        best_g = g
            if best_g == -1:
                return None, float('inf')
            placement[best_g].append(m)
            R[best_g] -= s
            L[best_g] += w
            P[best_g] += D  # since P' = (L+w) - T*(R-s) = P + (w + T*s)

        max_k = 0.0
        for g in range(gpu_num):
            if L[g] == 0.0:
                continue
            if R[g] <= 0:
                return None, float('inf')
            kv = L[g] / R[g]
            if kv > max_k:
                max_k = kv
        return placement, max_k

    # Lower bound on optimal max KVPR
    lb = 0.0
    for m in models:
        rem = GPU_MEM_SIZE - m.model_size
        if rem <= 0:
            raise ValueError("Model too large for GPU.")
        lb = max(lb, (m.req_rate / m.slo) / rem)
    denom = total_mem - total_size
    if denom <= 0:
        raise ValueError("Insufficient remaining memory.")
    lb = max(lb, total_load / denom)

    # Find an initial feasible threshold by doubling
    T = max(lb, 1e-9)
    placement, obj = place_with_threshold(T)
    tries = 0
    while placement is None and tries < 40:
        T *= 2.0
        placement, obj = place_with_threshold(T)
        tries += 1

    if placement is None:
        # Fallback: simple greedy that minimizes resulting max KVPR
        placement = {g: [] for g in range(gpu_num)}
        R = [GPU_MEM_SIZE for _ in range(gpu_num)]
        L = [0.0 for _ in range(gpu_num)]
        for m in sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True):
            w = m.req_rate / m.slo
            s = m.model_size
            best_g = -1
            best_val = float('inf')
            for g in range(gpu_num):
                if s > R[g]:
                    continue
                mx = 0.0
                for h in range(gpu_num):
                    l = L[h] + (w if h == g else 0.0)
                    r = R[h] - (s if h == g else 0.0)
                    if l == 0.0:
                        kv = 0.0
                    else:
                        kv = float('inf') if r <= 0 else l / r
                    if kv > mx:
                        mx = kv
                if mx < best_val:
                    best_val = mx
                    best_g = g
            if best_g == -1:
                raise ValueError("Unable to place models on available GPUs with given memory.")
            placement[best_g].append(m)
            R[best_g] -= s
            L[best_g] += w
        return placement

    # Binary search on threshold to minimize the maximum KVPR
    lo, hi = lb, max(T, obj)
    best_pl = placement
    for _ in range(30):
        mid = (lo + hi) / 2.0
        pl, _ = place_with_threshold(mid)
        if pl is not None:
            best_pl = pl
            hi = mid
        else:
            lo = mid
    return best_pl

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
