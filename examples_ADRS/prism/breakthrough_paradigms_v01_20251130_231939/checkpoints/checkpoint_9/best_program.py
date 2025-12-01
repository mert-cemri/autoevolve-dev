GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a placement minimizing the maximum KVPR:
    KVPR_g = sum(a_i) / (M - sum(b_i)) on each GPU, where a_i=req_rate/slo and b_i=model_size.
    Uses a binary search over target KVPR with a feasibility check via best-fit packing.
    """
    if gpu_num <= 0:
        raise ValueError("gpu_num must be positive")
    if not models:
        return {i: [] for i in range(gpu_num)}

    M = float(GPU_MEM_SIZE)
    eps = 1e-12

    # Precompute per-model stats
    a_by_id = {}
    b_by_id = {}
    for m in models:
        b = float(m.model_size)
        if b > M:
            shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {shared_kv}"
            )
        a_by_id[id(m)] = float(m.req_rate) / float(m.slo) if m.slo != 0 else float('inf')
        b_by_id[id(m)] = b

    items = [(m, a_by_id[id(m)], b_by_id[id(m)]) for m in models]

    # Feasibility check for a given target T using dual-capacity (weight and memory) best-fit
    def try_pack(T):
        placement = {i: [] for i in range(gpu_num)}
        rem_mem = [M] * gpu_num
        rem_w = [T * M] * gpu_num

        # sort by decreasing weight, then size
        ordered = sorted(items, key=lambda x: (x[1] + T * x[2], x[2]), reverse=True)
        for m, a, b in ordered:
            w = a + T * b
            best_gpu = None
            best_slack = float('inf')
            for g in range(gpu_num):
                if rem_mem[g] + eps >= b and rem_w[g] + eps >= w:
                    slack = rem_w[g] - w
                    # best-fit on weight, tie-break on leaving more memory
                    if slack < best_slack - eps or (abs(slack - best_slack) <= eps and rem_mem[g] - b > (rem_mem[best_gpu] - b if best_gpu is not None else -1)):
                        best_slack = slack
                        best_gpu = g
            if best_gpu is None:
                return None
            placement[best_gpu].append(m)
            rem_mem[best_gpu] -= b
            rem_w[best_gpu] -= w
        return placement

    # Memory-only fallback (first-fit decreasing by size)
    def memory_ffd():
        placement = {i: [] for i in range(gpu_num)}
        rem_mem = [M] * gpu_num
        for m, a, b in sorted(items, key=lambda x: (x[2], x[1]), reverse=True):
            best = None
            best_rem = -1.0
            for g in range(gpu_num):
                if rem_mem[g] + eps >= b and rem_mem[g] - b > best_rem:
                    best_rem = rem_mem[g] - b
                    best = g
            if best is None:
                return None
            placement[best].append(m)
            rem_mem[best] -= b
        return placement

    # Find an upper bound T where packing succeeds by doubling
    T_low, T_high = 0.0, 1.0
    best_place = None
    for _ in range(60):
        cand = try_pack(T_high)
        if cand is not None:
            best_place = cand
            break
        T_high *= 2.0

    # If even very large T fails, try memory-only packing (may be infeasible overall)
    if best_place is None:
        mem_place = memory_ffd()
        if mem_place is not None:
            return mem_place
        # Could not place: report remaining memory for compatibility
        shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]
        raise ValueError(
            f"Unable to place models on available GPUs. Remaining per-GPU memory: {shared_kv}"
        )

    # Binary search to tighten T
    for _ in range(32):
        mid = 0.5 * (T_low + T_high)
        cand = try_pack(mid)
        if cand is not None:
            best_place = cand
            T_high = mid
        else:
            T_low = mid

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