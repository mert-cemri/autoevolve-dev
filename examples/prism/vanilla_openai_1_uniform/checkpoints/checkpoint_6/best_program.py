GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    """
    # Sort by request pressure contribution (r/s), highest first
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)

    # Per-GPU state
    placement = {i: [] for i in range(gpu_num)}
    free = [GPU_MEM_SIZE] * gpu_num             # remaining memory
    load = [0.0] * gpu_num                      # sum of r_j / s_j
    eps = 1e-9

    # Assign each model to minimize the resulting global max KVPR
    for m in sorted_models:
        w = m.req_rate / m.slo
        best_idx, best_max, best_free_after = None, float('inf'), -1.0

        for i in range(gpu_num):
            if m.model_size <= free[i]:
                new_free = free[i] - m.model_size
                # Compute global max KVPR if placed on GPU i
                cand_max = 0.0
                for j in range(gpu_num):
                    if j == i:
                        kv = (load[j] + w) / max(new_free, eps)
                    else:
                        kv = load[j] / max(free[j], eps)
                    if kv > cand_max:
                        cand_max = kv

                # Tie-break by leaving more free memory
                if cand_max < best_max or (cand_max == best_max and new_free > best_free_after):
                    best_max, best_idx, best_free_after = cand_max, i, new_free

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. Remaining per-GPU memory: {free}"
            )

        placement[best_idx].append(m)
        load[best_idx] += w
        free[best_idx] -= m.model_size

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
