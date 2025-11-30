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
    # Sort by per-model KV pressure weight (r/s), tie-break by larger size first
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    mem = [GPU_MEM_SIZE for _ in range(gpu_num)]     # remaining memory per GPU
    load = [0.0 for _ in range(gpu_num)]            # sum of r_j / s_j per GPU

    for model in sorted_models:
        w = model.req_rate / model.slo
        size = model.model_size

        # Current KVPR per GPU before placing this model
        cur_ratio = [(load[g] / mem[g]) if mem[g] > 0 else float('inf') for g in range(gpu_num)]

        best_idx = None
        best_obj = float('inf')
        best_mem_left = -1.0

        for g in range(gpu_num):
            if size <= mem[g]:
                new_mem = mem[g] - size
                new_ratio_g = (load[g] + w) / new_mem if new_mem > 0 else float('inf')
                # Max KVPR across all GPUs if we place this model on GPU g
                other_max = max(cur_ratio[j] for j in range(gpu_num) if j != g) if gpu_num > 1 else 0.0
                candidate = new_ratio_g if new_ratio_g > other_max else other_max

                # Minimize resulting max-KVPR; tie-break by leaving more memory
                if candidate < best_obj or (candidate == best_obj and new_mem > best_mem_left):
                    best_obj = candidate
                    best_idx = g
                    best_mem_left = new_mem

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {mem}"
            )

        placement[best_idx].append(model)
        load[best_idx] += w
        mem[best_idx] -= size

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
