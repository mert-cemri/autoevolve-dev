GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    # Minimize max KVPR via binary search on target T using a feasibility check:
    # Feasible if we can pack items with size c_j = w_j + T*s_j into gpu bins with
    # capacity T*GPU_MEM_SIZE, while also respecting memory s_j <= remaining_mem.
    if gpu_num <= 0:
        return {}
    total_size = sum(m.model_size for m in models)
    if total_size > gpu_num * GPU_MEM_SIZE:
        raise ValueError("Total model size exceeds aggregate GPU memory")
    for m in models:
        if m.model_size > GPU_MEM_SIZE:
            raise ValueError("Model size exceeds single GPU memory")

    def try_place(T):
        R = [GPU_MEM_SIZE] * gpu_num               # remaining memory
        S = [T * GPU_MEM_SIZE] * gpu_num           # KVPR slack = T*R - W
        P = {i: [] for i in range(gpu_num)}
        items = sorted(models, key=lambda m: (m.req_rate / m.slo) + T * m.model_size, reverse=True)
        for m in items:
            s = m.model_size
            w = m.req_rate / m.slo
            c = w + T * s
            best = None
            best_res = float('inf')
            for i in range(gpu_num):
                if s <= R[i] and c <= S[i] + 1e-12:
                    res = S[i] - c  # best-fit to tighten slack
                    if res < best_res:
                        best_res = res
                        best = i
            if best is None:
                return None
            P[best].append(m)
            R[best] -= s
            S[best] -= c
        return P

    hi = 1.0
    ans = try_place(hi)
    tries = 0
    while ans is None and hi < 1e12:
        hi *= 2.0
        ans = try_place(hi)
        tries += 1
        if tries > 60:
            break
    if ans is None:
        # Fallback: memory-only best-fit to guarantee feasibility when possible
        R = [GPU_MEM_SIZE] * gpu_num
        P = {i: [] for i in range(gpu_num)}
        for m in sorted(models, key=lambda x: x.model_size, reverse=True):
            idx = max((i for i in range(gpu_num) if m.model_size <= R[i]), key=lambda i: R[i], default=None)
            if idx is None:
                raise ValueError("Unable to place model by memory")
            P[idx].append(m)
            R[idx] -= m.model_size
        return P

    lo = 0.0
    for _ in range(25):
        mid = (lo + hi) / 2.0
        cand = try_place(mid)
        if cand is not None:
            hi = mid
            ans = cand
        else:
            lo = mid
    return ans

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
