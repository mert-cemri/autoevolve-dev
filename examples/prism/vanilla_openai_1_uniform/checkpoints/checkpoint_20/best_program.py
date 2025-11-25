GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.

    We use a binary search on the optimal max-KVPR threshold T. For a given T,
    the feasibility condition on a GPU becomes:
        sum(w_j) + T * sum(size_j) <= T * GPU_MEM_SIZE
    which allows reduction to packing items of augmented weight a_j = w_j + T*size_j
    into gpu_num bins of capacity T*GPU_MEM_SIZE. We use best-fit-decreasing to test
    feasibility and retrieve a placement.
    """
    if gpu_num <= 0:
        return {}

    M = GPU_MEM_SIZE
    ms = list(models)
    n = len(ms)

    # Basic feasibility checks
    for m in ms:
        if m.model_size > M:
            raise ValueError(f"Model size {m.model_size} GB exceeds single GPU memory {M} GB.")
    total_size = sum(m.model_size for m in ms)
    if total_size > gpu_num * M:
        raise ValueError("Total model sizes exceed total GPU memory.")

    w = [m.req_rate / m.slo for m in ms]
    s = [m.model_size for m in ms]
    total_w = sum(w)
    eps = 1e-9

    def pack_with_T(T):
        cap = T * M
        cap_rem = [cap] * gpu_num   # augmented capacity per GPU
        mem_rem = [M] * gpu_num     # memory per GPU (redundant safety)
        placement_idx = {i: [] for i in range(gpu_num)}

        # Best-Fit-Decreasing on augmented weights
        order = sorted(range(n), key=lambda i: (w[i] + T * s[i], s[i], w[i]), reverse=True)
        for idx in order:
            a = w[idx] + T * s[idx]
            sz = s[idx]
            best_gpu = -1
            best_slack = float('inf')
            for g in range(gpu_num):
                if a <= cap_rem[g] + 1e-12 and sz <= mem_rem[g] + 1e-12:
                    slack = cap_rem[g] - a
                    if slack < best_slack:
                        best_slack = slack
                        best_gpu = g
            if best_gpu == -1:
                return False, None
            cap_rem[best_gpu] -= a
            mem_rem[best_gpu] -= sz
            placement_idx[best_gpu].append(idx)

        placement = {g: [ms[i] for i in placement_idx[g]] for g in range(gpu_num)}
        return True, placement

    # Lower and upper bounds for T
    denom_total = gpu_num * M - total_size
    lb_total = max(0.0, total_w / max(denom_total, eps))
    lb_indiv = max(((w[i] / max(M - s[i], eps)) for i in range(n)), default=0.0)
    lo = max(lb_total, lb_indiv)
    hi = max(lo, 1e-9)

    feasible, best_place = pack_with_T(hi)
    it = 0
    while not feasible and it < 60:
        hi *= 2.0
        feasible, best_place = pack_with_T(hi)
        it += 1
    if not feasible:
        # Fallback to previous greedy method if numeric issues arise
        sorted_models = sorted(ms, key=lambda m: (m.req_rate / m.slo), reverse=True)
        placement = {i: [] for i in range(gpu_num)}
        free = [M] * gpu_num
        load = [0.0] * gpu_num
        for m in sorted_models:
            wj = m.req_rate / m.slo
            best_idx, best_max, best_free_after = None, float('inf'), -1.0
            for i in range(gpu_num):
                if m.model_size <= free[i]:
                    new_free = free[i] - m.model_size
                    cand_max = 0.0
                    for j in range(gpu_num):
                        if j == i:
                            kv = (load[j] + wj) / max(new_free, eps)
                        else:
                            kv = load[j] / max(free[j], eps)
                        if kv > cand_max:
                            cand_max = kv
                    if cand_max < best_max or (cand_max == best_max and new_free > best_free_after):
                        best_max, best_idx, best_free_after = cand_max, i, new_free
            if best_idx is None:
                raise ValueError("Unable to place model.")
            placement[best_idx].append(m)
            load[best_idx] += wj
            free[best_idx] -= m.model_size
        return placement

    # Binary search to refine T and placement
    for _ in range(30):
        mid = (lo + hi) / 2.0
        feas, place = pack_with_T(mid)
        if feas:
            hi = mid
            best_place = place
        else:
            lo = mid

    return best_place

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
