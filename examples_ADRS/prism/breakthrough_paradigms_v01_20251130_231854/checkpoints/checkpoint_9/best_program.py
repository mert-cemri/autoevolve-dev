GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Minimize max KVPR via binary search on T with augmented-weight bin packing.
    Feasible(T) if we can partition models so for each GPU:
        sum(w) + T*sum(size) <= T*GPU_MEM_SIZE  and sum(size) < GPU_MEM_SIZE
    where w = req_rate/slo.
    """
    if gpu_num <= 0:
        return {}
    G = float(GPU_MEM_SIZE)
    eps = 1e-9
    placement = {g: [] for g in range(gpu_num)}
    if not models:
        return placement

    # Prepare per-model metrics
    meta = []
    for m in models:
        s = float(m.model_size)
        if s >= G - eps:
            raise ValueError(f"Model size {s} >= GPU memory {G}")
        slo = float(getattr(m, "slo", 0.0))
        r = float(getattr(m, "req_rate", 0.0))
        w = r / slo if slo > 0 else 1e18  # penalize invalid SLO
        meta.append((m, s, w))

    if sum(s for _, s, _ in meta) >= gpu_num * G - eps:
        raise ValueError("Total model sizes exceed cluster capacity")

    # Feasibility check for a given T
    def feasible(T, build=False):
        cap = T * G
        mem = [0.0] * gpu_num
        aug = [0.0] * gpu_num
        bins = [[] for _ in range(gpu_num)]
        # First-Fit Decreasing on augmented weight
        for m, s, w in sorted(meta, key=lambda x: x[2] + T * x[1], reverse=True):
            chosen = None
            for g in range(gpu_num):
                if mem[g] + s < G - eps and aug[g] + (w + T * s) <= cap + eps:
                    chosen = g
                    break
            if chosen is None:
                return False, None
            mem[chosen] += s
            aug[chosen] += w + T * s
            bins[chosen].append(m)
        return True, bins if build else (True, None)

    # Find an upper bound T where placement is feasible by doubling
    ub = max(w / (G - s) for _, s, w in meta)
    if ub <= 0 or ub != ub:  # handle nan
        ub = 1.0
    ok, _ = feasible(ub)
    tries = 0
    while not ok and tries < 60:
        ub *= 2.0
        ok, _ = feasible(ub)
        tries += 1
    if not ok:
        raise ValueError("Unable to find feasible KVPR bound")

    # Binary search for minimal T
    lb = 0.0
    for _ in range(40):
        mid = 0.5 * (lb + ub)
        ok, _ = feasible(mid)
        if ok:
            ub = mid
        else:
            lb = mid

    ok, bins = feasible(ub, build=True)
    if not ok or bins is None:
        raise ValueError("Feasible assignment not found at final bound")
    return {i: bins[i] for i in range(gpu_num)}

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
