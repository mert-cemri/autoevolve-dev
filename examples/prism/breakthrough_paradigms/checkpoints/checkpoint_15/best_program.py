GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.

    Multi-start randomized greedy:
    - Try a deterministic strong baseline order (by r/s then size).
    - Then run multiple random restarts where model order is np.random.permutation.
    - For a given order, place each model to the GPU that minimizes the resulting max KVPR.
    - Keep the placement with the lowest final max KVPR.
    """
    import numpy as np

    n = len(models)
    if gpu_num <= 0 or n == 0:
        return {i: [] for i in range(max(gpu_num, 0))}

    # Deterministic greedy placer for a given model index order
    def place_by_order(order_idx):
        placement = {gid: [] for gid in range(gpu_num)}
        mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
        load = [0.0 for _ in range(gpu_num)]

        for idx in order_idx:
            model = models[idx]
            w = model.req_rate / model.slo
            size = model.model_size
            cur_ratio = [(load[g] / mem[g]) if mem[g] > 0 else float('inf') for g in range(gpu_num)]

            best_idx = None
            best_obj = float('inf')
            best_mem_left = -1.0

            for g in range(gpu_num):
                if size <= mem[g]:
                    new_mem = mem[g] - size
                    new_ratio_g = (load[g] + w) / new_mem if new_mem > 0 else float('inf')
                    other_max = max(cur_ratio[j] for j in range(gpu_num) if j != g) if gpu_num > 1 else 0.0
                    candidate = new_ratio_g if new_ratio_g > other_max else other_max

                    if candidate < best_obj or (candidate == best_obj and new_mem > best_mem_left):
                        best_obj = candidate
                        best_idx = g
                        best_mem_left = new_mem

            if best_idx is None:
                return None, float('inf')

            placement[best_idx].append(model)
            load[best_idx] += w
            mem[best_idx] -= size

        # Compute final max KVPR
        max_kvpr = 0.0
        for g in range(gpu_num):
            den = mem[g]
            kv = float('inf') if den <= 0 else (load[g] / den)
            if kv > max_kvpr:
                max_kvpr = kv
        return placement, max_kvpr

    # Baseline order: by r/s then size (desc)
    base_order = sorted(range(n), key=lambda i: (models[i].req_rate / models[i].slo, models[i].model_size), reverse=True)

    best_place, best_obj = place_by_order(base_order)

    # Random restarts with numpy.random.permutation
    np.random.seed(0)  # reproducible exploration
    restarts = 32
    for _ in range(restarts):
        order = np.random.permutation(n)
        candidate_place, obj = place_by_order(order)
        if candidate_place is not None and (best_place is None or obj < best_obj):
            best_place, best_obj = candidate_place, obj

    if best_place is None:
        # Fallback: raise a clear error consistent with memory constraint
        raise ValueError("Unable to place all models within GPU memory constraints.")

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
