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
    if gpu_num <= 0:
        return {}
    G = GPU_MEM_SIZE

    # Precompute per-model weight w = req_rate/slo and size s
    items = []
    for m in models:
        s = m.model_size
        if s > G:
            raise ValueError(f"Model of size {s} GB exceeds GPU memory {G} GB")
        w = m.req_rate / m.slo
        items.append((m, w, s))

    # Feasibility under target max-KVPR T using Best-Fit-Decreasing on transformed weights
    # For a GPU: sum(w_i) / (G - sum(s_i)) <= T  <=>  sum(w_i + T*s_i) <= T*G
    def feasible(T, assign=False):
        cap = T * G
        arr = sorted(items, key=lambda x: (x[1] + T * x[2], x[2]), reverse=True)
        used_cap = [0.0] * gpu_num   # sum(w + T*s)
        used_mem = [0.0] * gpu_num   # sum(s)
        placement = {i: [] for i in range(gpu_num)} if assign else None
        for m, w, s in arr:
            a = w + T * s
            best = -1
            best_slack = float('inf')
            for i in range(gpu_num):
                if used_mem[i] + s <= G and used_cap[i] + a <= cap:
                    slack = cap - (used_cap[i] + a)
                    if slack < best_slack:
                        best_slack = slack
                        best = i
            if best == -1:
                return False if not assign else (False, None)
            used_cap[best] += a
            used_mem[best] += s
            if assign:
                placement[best].append(m)
        return True if not assign else (True, placement)

    # Find an upper bound on T by doubling until feasible
    base = 0.0
    for _, w, s in items:
        denom = max(G - s, 1e-12)
        base = max(base, w / denom)
    lo = max(base, 1e-9)
    hi = lo
    ok = feasible(hi)
    steps = 0
    while not ok and hi < 1e12 and steps < 60:
        hi *= 2.0
        ok = feasible(hi)
        steps += 1

    # If even huge T is infeasible (e.g., pathological), fallback to greedy
    if not ok:
        placement = {i: [] for i in range(gpu_num)}
        rem = [G] * gpu_num
        load = [0.0] * gpu_num
        # Greedy projected-max KVPR placement
        for m, w, s in sorted(items, key=lambda x: (x[1] / max(G - x[2], 1e-9), x[2]), reverse=True):
            best_i, best_val = None, float("inf")
            for i in range(gpu_num):
                if s <= rem[i] and rem[i] > 0:
                    new_mem = rem[i] - s
                    kv_local = (load[i] + w) / new_mem if new_mem > 0 else float('inf')
                    other = 0.0
                    for j in range(gpu_num):
                        if j == i: continue
                        v = load[j] / rem[j] if rem[j] > 0 else float('inf')
                        if v > other: other = v
                    cand = kv_local if kv_local > other else other
                    if cand < best_val:
                        best_val, best_i = cand, i
            if best_i is None:
                raise ValueError("Unable to place model")
            placement[best_i].append(m)
            load[best_i] += w
            rem[best_i] -= s
        return placement

    # Binary search for minimal feasible T
    for _ in range(35):
        mid = (lo + hi) / 2.0
        if feasible(mid):
            hi = mid
        else:
            lo = mid

    ok, placement = feasible(hi, assign=True)
    if not ok:
        ok, placement = feasible(hi * 1.0000001, assign=True)
    return placement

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
