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
    # Sort by estimated KVPR impact: (r/slo) / (GPU_MEM_SIZE - size), tie-break by size
    def w(m): return m.req_rate / m.slo
    def impact(m):
        denom = GPU_MEM_SIZE - m.model_size
        return (w(m) / denom) if denom > 0 else float('inf')
    sorted_models = sorted(models, key=lambda m: (impact(m), m.model_size), reverse=True)

    # Per-GPU state
    placement = {i: [] for i in range(gpu_num)}
    rem_mem = [GPU_MEM_SIZE] * gpu_num
    sum_w = [0.0] * gpu_num

    # Assign each model to minimize the projected global max KVPR after placement
    for model in sorted_models:
        s = model.model_size
        wm = w(model)

        best_gpu = None
        best_obj = float('inf')
        best_after_mem = -1.0
        best_local_kvpr = float('inf')

        # Current KVPRs per GPU
        curr_kvpr = []
        for i in range(gpu_num):
            curr_kvpr.append(sum_w[i] / rem_mem[i] if rem_mem[i] > 0 else float('inf'))

        for gid in range(gpu_num):
            if s <= rem_mem[gid] and rem_mem[gid] > 0:
                new_mem = rem_mem[gid] - s
                cand_local = (sum_w[gid] + wm) / new_mem if new_mem > 0 else float('inf')

                # Max KVPR across GPUs if we place on gid
                max_other = -float('inf')
                for j in range(gpu_num):
                    if j == gid:
                        continue
                    kv = curr_kvpr[j]
                    if kv > max_other:
                        max_other = kv
                projected_max = max(max_other, cand_local)

                # Prefer lower projected max KVPR, then more remaining mem, then lower local KVPR
                if (projected_max < best_obj or
                    (projected_max == best_obj and new_mem > best_after_mem) or
                    (projected_max == best_obj and new_mem == best_after_mem and cand_local < best_local_kvpr)):
                    best_obj = projected_max
                    best_gpu = gid
                    best_after_mem = new_mem
                    best_local_kvpr = cand_local

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {s} GB on any GPU. Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_gpu].append(model)
        sum_w[best_gpu] += wm
        rem_mem[best_gpu] -= s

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
