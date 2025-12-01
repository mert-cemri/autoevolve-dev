GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Minimize the maximum KVPR using a bin-search on T where each GPU bin has
    capacity T*GPU_MEM_SIZE and each model consumes w + T*size (w=req_rate/slo).
    This ensures both memory fit and KVPR <= T on every GPU.
    """
    if gpu_num <= 0:
        return {}
    M = GPU_MEM_SIZE
    placement_template = {i: [] for i in range(gpu_num)}
    if not models:
        return placement_template

    def w(m): return m.req_rate / m.slo

    # Basic feasibility checks
    for m in models:
        if m.model_size > M or (m.model_size >= M and w(m) > 0):
            raise ValueError(f"Unable to place model of size {m.model_size} GB on {M} GB GPU")

    # Greedy Best-Fit-Decreasing packing for a given T
    def pack(T, return_map=False):
        C = T * M
        items = sorted([(w(m) + T * m.model_size, m.model_size, m) for m in models], key=lambda x: x[0], reverse=True)
        rem = [C] * gpu_num
        mem = [0.0] * gpu_num
        mp = {i: [] for i in range(gpu_num)}
        for cw, sz, m in items:
            best_i, best_gap = -1, float('inf')
            for i in range(gpu_num):
                if cw <= rem[i] and mem[i] + sz <= M:
                    gap = rem[i] - cw
                    if gap < best_gap:
                        best_gap, best_i = gap, i
            if best_i == -1:
                return None if return_map else False
            rem[best_i] -= cw
            mem[best_i] += sz
            mp[best_i].append(m)
        return mp if return_map else True

    # Find an upper bound T with exponential search
    T = 1.0
    tries = 0
    ok = pack(T)
    while not ok and tries < 60:
        T *= 2.0
        tries += 1
        ok = pack(T)
    if not ok:
        raise ValueError("Unable to place models within GPUs")

    # Binary search for minimal feasible T, keep best placement
    lo, hi = 0.0, T
    best = pack(hi, return_map=True)
    for _ in range(32):
        mid = (lo + hi) / 2.0
        if mid <= 0:
            mid = 1e-9
        res = pack(mid, return_map=True)
        if res:
            best, hi = res, mid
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