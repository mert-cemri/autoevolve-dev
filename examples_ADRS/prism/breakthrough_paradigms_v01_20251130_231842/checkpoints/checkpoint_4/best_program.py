GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Place models to GPUs to minimize the maximum KVPR using a binary search
    over a KVPR threshold T with Best-Fit-Decreasing feasibility checks.

    KVPR per GPU: sum(req_rate/slo) / (GPU_MEM_SIZE - sum(model_size)).
    Via transformation, feasibility for a threshold T is equivalent to packing
    items with augmented size a_i = val_i + T * size_i into bins of capacity
    B = T * GPU_MEM_SIZE, where val_i = req_rate/slo and size_i = model_size.
    """
    EPS = 1e-9
    if gpu_num <= 0:
        return {}

    # Quick feasibility checks
    total_size = sum(getattr(m, "model_size", 0.0) for m in models)
    if total_size > gpu_num * GPU_MEM_SIZE + 1e-9:
        raise ValueError("Total model size exceeds total GPU memory.")
    for m in models:
        if m.model_size > GPU_MEM_SIZE + 1e-9:
            raise ValueError(f"Model of size {m.model_size} exceeds single GPU memory.")

    def val(m):
        return m.req_rate / max(m.slo, EPS)

    items = [(i, m.model_size, val(m), m) for i, m in enumerate(models)]
    if not items:
        return {i: [] for i in range(gpu_num)}

    def try_place(T):
        cap_aug = T * GPU_MEM_SIZE
        # Sort by augmented size descending
        items_sorted = sorted(items, key=lambda x: x[2] + T * x[1], reverse=True)
        rem_aug = [cap_aug] * gpu_num
        mem_left = [GPU_MEM_SIZE] * gpu_num
        placement = [[] for _ in range(gpu_num)]
        for _, sz, v, obj in items_sorted:
            cost = v + T * sz
            best = -1
            best_rem = float('inf')
            for g in range(gpu_num):
                if cost <= rem_aug[g] + 1e-12 and sz <= mem_left[g] + 1e-12:
                    new_rem = rem_aug[g] - cost
                    if new_rem < best_rem:
                        best_rem = new_rem
                        best = g
            if best == -1:
                return None
            rem_aug[best] -= cost
            mem_left[best] -= sz
            placement[best].append(obj)
        return placement

    # Find an upper bound T_high where placement is feasible
    T_low, T_high = 0.0, 1.0
    placed = None
    for _ in range(40):
        res = try_place(T_high)
        if res is not None:
            placed = res
            break
        T_high *= 2.0

    if placed is None:
        # Fallback: Best-Fit-Decreasing by size only (guarantees memory fit if possible)
        placement = [[] for _ in range(gpu_num)]
        mem_left = [GPU_MEM_SIZE] * gpu_num
        for _, sz, _, obj in sorted(items, key=lambda x: x[1], reverse=True):
            best = -1
            best_left = float('inf')
            for g in range(gpu_num):
                if sz <= mem_left[g] + 1e-12:
                    left = mem_left[g] - sz
                    if left < best_left:
                        best_left = left
                        best = g
            if best == -1:
                raise ValueError("Unable to place models within memory constraints.")
            mem_left[best] -= sz
            placement[best].append(obj)
        return {i: placement[i] for i in range(gpu_num)}

    # Binary search for minimal feasible T
    for _ in range(40):
        mid = (T_low + T_high) / 2.0
        res = try_place(mid)
        if res is not None:
            placed = res
            T_high = mid
        else:
            T_low = mid

    return {i: placed[i] for i in range(gpu_num)}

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