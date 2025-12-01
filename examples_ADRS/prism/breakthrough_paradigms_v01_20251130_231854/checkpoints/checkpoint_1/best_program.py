GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Place models to minimize the maximum KVPR across GPUs while respecting memory.
    KVPR(g) = sum_j (r_j/s_j) / (GPU_MEM_SIZE - sum_j model_size_j) for models on GPU g.
    """
    if gpu_num <= 0:
        return {}

    def safe_div(n, d):
        return n / d if d > 0 else float('inf')

    # Precompute per-model metrics
    meta = []
    for m in models:
        size = float(m.model_size)
        w = float(m.req_rate) / float(m.slo) if getattr(m, "slo", 0) not in (0, 0.0) else float('inf')
        base = safe_div(w, GPU_MEM_SIZE - size)  # pressure if alone on a GPU
        meta.append((m, size, w, base))

    # Order models by "base KVPR" descending, tie-break by size (larger first)
    meta.sort(key=lambda t: (t[3], t[1]), reverse=True)

    # Initialize per-GPU states
    placement = {g: [] for g in range(gpu_num)}
    rem_mem = [float(GPU_MEM_SIZE) for _ in range(gpu_num)]
    wsum = [0.0 for _ in range(gpu_num)]

    # Greedy min-max: choose placement that minimizes the projected global max KVPR
    for m, size, w, _ in meta:
        best_gpu = None
        best_global_max = float('inf')
        best_rem_after = -1.0

        for g in range(gpu_num):
            if size > rem_mem[g]:
                continue

            # Projected states
            proj_wsum_g = wsum[g] + w
            proj_rem_g = rem_mem[g] - size

            # Compute projected max KVPR across all GPUs
            max_kvpr = 0.0
            for gg in range(gpu_num):
                if gg == g:
                    kv = safe_div(proj_wsum_g, proj_rem_g)
                else:
                    kv = safe_div(wsum[gg], rem_mem[gg])
                if kv > max_kvpr:
                    max_kvpr = kv

            # Prefer lower projected max KVPR; tie-break by larger remaining memory
            if (max_kvpr < best_global_max) or (
                max_kvpr == best_global_max and proj_rem_g > best_rem_after
            ):
                best_global_max = max_kvpr
                best_gpu = g
                best_rem_after = proj_rem_g

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {size} GB on any GPU. Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_gpu].append(m)
        wsum[best_gpu] += w
        rem_mem[best_gpu] -= size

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
