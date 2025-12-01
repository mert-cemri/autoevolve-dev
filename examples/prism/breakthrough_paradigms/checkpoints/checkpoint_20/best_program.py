GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Minimize the maximum KVPR via binary-search on t with First-Fit-Decreasing (FFD)
    using the transformed capacity formulation:
      Find smallest t such that for each GPU g, sum(w_i) <= t * (M - sum(s_i)),
      where w_i = req_rate/slo and s_i = model_size on that GPU.
    For a fixed t, define cost_i = w_i + t*s_i and per-GPU capacity cap = t*M,
    with an additional memory constraint sum(s_i) <= M. Feasibility is checked
    by FFD on items sorted by cost_i descending.
    """
    import numpy as np

    M = float(GPU_MEM_SIZE)
    n = len(models)
    if gpu_num <= 0:
        return {}

    # Extract weights (w) and sizes (s)
    w = np.array([m.req_rate / m.slo for m in models], dtype=float)
    s = np.array([m.model_size for m in models], dtype=float)

    # Basic memory feasibility checks
    if np.any(s > M) or float(s.sum()) > gpu_num * M:
        raise ValueError("Unable to place models within memory constraints.")

    # FFD feasibility check for a given t. Optionally returns bins (indices per GPU).
    def ffd_bins(t, need_bins=False):
        cap_cost = t * M
        rem_cost = np.full(gpu_num, cap_cost, dtype=float)
        rem_mem = np.full(gpu_num, M, dtype=float)
        cost = w + t * s
        order = np.argsort(-cost)  # descending by (w + t*s)
        bins = [[] for _ in range(gpu_num)] if need_bins else None

        for idx in order:
            placed = False
            # First-Fit pass
            for g in range(gpu_num):
                if s[idx] <= rem_mem[g] and cost[idx] <= rem_cost[g]:
                    rem_mem[g] -= s[idx]
                    rem_cost[g] -= cost[idx]
                    if need_bins:
                        bins[g].append(int(idx))
                    placed = True
                    break
            # Fallback: try GPUs ordered by largest remaining memory
            if not placed:
                g_order = np.argsort(-rem_mem)
                for g in g_order:
                    if s[idx] <= rem_mem[g] and cost[idx] <= rem_cost[g]:
                        rem_mem[g] -= s[idx]
                        rem_cost[g] -= cost[idx]
                        if need_bins:
                            bins[g].append(int(idx))
                        placed = True
                        break
                if not placed:
                    return False, None
        return True, bins

    # Exponential search to find a feasible high bound for t
    low, high = 0.0, 1.0
    feasible, _ = ffd_bins(high, need_bins=False)
    steps = 0
    while not feasible and steps < 50 and high < 1e12:
        high *= 2.0
        feasible, _ = ffd_bins(high, need_bins=False)
        steps += 1
    if not feasible:
        # If still infeasible at huge t, memory constraints likely block placement
        raise ValueError("Unable to place models within memory constraints.")

    # Binary search for smallest feasible t
    for _ in range(30):
        mid = (low + high) / 2.0
        ok, _ = ffd_bins(mid, need_bins=False)
        if ok:
            high = mid
        else:
            low = mid

    # Construct final placement with t = high
    _, bins = ffd_bins(high, need_bins=True)
    placement = {g: [] for g in range(gpu_num)}
    for g in range(gpu_num):
        for idx in bins[g]:
            placement[g].append(models[idx])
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
