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
    if not models:
        return {gpu_id: [] for gpu_id in range(gpu_num)}
    # Basic memory feasibility checks
    total_mem = gpu_num * GPU_MEM_SIZE
    sum_model_mem = 0.0
    for m in models:
        if m.model_size > GPU_MEM_SIZE:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {[GPU_MEM_SIZE for _ in range(gpu_num)]}"
            )
        sum_model_mem += m.model_size
    if sum_model_mem > total_mem:
        raise ValueError(
            "Unable to place models: total model memory exceeds aggregate GPU memory."
        )

    # Precompute arrays for fast access
    sizes = [float(m.model_size) for m in models]
    rates = [float(m.req_rate) for m in models]
    slos = [float(m.slo) for m in models]
    rhat = [r / s if s != 0 else 0.0 for r, s in zip(rates, slos)]  # r_j / s_j
    idx_all = list(range(len(models)))

    def try_pack(T):
        # Returns (success, placement_dict)
        # We try several orderings and placement heuristics.
        def attempt(order, prefer="c"):
            remaining_m = [float(GPU_MEM_SIZE) for _ in range(gpu_num)]
            remaining_c = [T * float(GPU_MEM_SIZE) for _ in range(gpu_num)]
            placement_idx = {gpu_id: [] for gpu_id in range(gpu_num)}
            for j in order:
                c_j = rhat[j] + T * sizes[j]
                s_j = sizes[j]
                best_gpu = None
                best_key = None
                for g in range(gpu_num):
                    if remaining_m[g] >= s_j and remaining_c[g] >= c_j:
                        # slacks after placing
                        c_slack = remaining_c[g] - c_j
                        m_slack = remaining_m[g] - s_j
                        if prefer == "c":
                            key = (c_slack, m_slack)
                        elif prefer == "m":
                            key = (m_slack, c_slack)
                        else:
                            # balanced normalized slack
                            # Avoid division by zero
                            m_norm = m_slack / (GPU_MEM_SIZE if GPU_MEM_SIZE != 0 else 1.0)
                            c_norm = c_slack / (T * GPU_MEM_SIZE if T * GPU_MEM_SIZE != 0 else 1.0)
                            key = (max(m_norm, c_norm), m_slack + c_slack)
                        if best_key is None or key < best_key:
                            best_key = key
                            best_gpu = g
                if best_gpu is None:
                    return False, None
                placement_idx[best_gpu].append(j)
                remaining_m[best_gpu] -= s_j
                remaining_c[best_gpu] -= c_j
            # Build placement dict using original model objects
            placement = {gpu_id: [models[j] for j in placement_idx[gpu_id]] for gpu_id in range(gpu_num)}
            return True, placement

        # Orderings to try
        costs = [rhat[i] + T * sizes[i] for i in idx_all]
        # Different deterministic orderings
        orders = [
            tuple(sorted(idx_all, key=lambda j: (costs[j], sizes[j], rhat[j]), reverse=True)),
            tuple(sorted(idx_all, key=lambda j: (sizes[j], rhat[j]), reverse=True)),
            tuple(sorted(idx_all, key=lambda j: (rhat[j], sizes[j]), reverse=True)),
        ]
        # Placement preferences
        prefs = ("c", "m", "b")
        seen_orders = set()
        for ordv in orders:
            if ordv in seen_orders:
                continue
            seen_orders.add(ordv)
            for pref in prefs:
                ok, pl = attempt(ordv, prefer=pref)
                if ok:
                    return True, pl
        return False, None

    # Exponential search to find an initial feasible T
    T_low = 0.0
    T_high = 1.0
    best_pl = None
    found = False
    # A cap to avoid excessive loops
    for _ in range(60):
        ok, pl = try_pack(T_high)
        if ok:
            found = True
            best_pl = pl
            break
        T_high *= 2.0
    if not found:
        # Fall back to a direct greedy that minimizes resulting KVPR incrementally
        # This ensures we still return a placement when possible.
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        rem_m = [float(GPU_MEM_SIZE) for _ in range(gpu_num)]
        sum_r = [0.0 for _ in range(gpu_num)]
        # Sort by size descending then rhat descending
        for j in sorted(idx_all, key=lambda j: (sizes[j], rhat[j]), reverse=True):
            best_g = None
            best_score = float("inf")
            for g in range(gpu_num):
                if sizes[j] <= rem_m[g]:
                    new_rem = rem_m[g] - sizes[j]
                    # Predicted KVPR if placed here
                    if new_rem > 0:
                        kvpr = (sum_r[g] + rhat[j]) / new_rem
                    else:
                        # If remaining memory is zero, kvpr is infinite unless request sum is zero
                        kvpr = float("inf") if (sum_r[g] + rhat[j]) > 0 else 0.0
                    # Prefer lower resulting kvpr; tie-break by preserving more memory
                    score = (kvpr, -new_rem)
                    if score < best_score:
                        best_score = score
                        best_g = g
            if best_g is None:
                raise ValueError(
                    f"Unable to place model of size {sizes[j]} GB on any GPU. "
                    f"Remaining per-GPU memory: {rem_m}"
                )
            placement[best_g].append(models[j])
            sum_r[best_g] += rhat[j]
            rem_m[best_g] -= sizes[j]
        return placement

    # Binary search to refine T
    # Maintain the best feasible placement found
    lo = T_low
    hi = T_high
    best_T = T_high
    iterations = 32
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        ok, pl = try_pack(mid)
        if ok:
            hi = mid
            best_T = mid
            best_pl = pl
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