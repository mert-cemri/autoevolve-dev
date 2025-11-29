GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    """
    # Sort by impact: (r/s) relative to remaining memory if placed on an empty GPU
    def _impact(m):
        r = m.req_rate / m.slo
        rem = GPU_MEM_SIZE - m.model_size
        return r / (rem if rem > 1e-9 else 1e-9)
    sorted_models = sorted(models, key=_impact, reverse=True)

    placement = {i: [] for i in range(gpu_num)}
    shared_kv = [GPU_MEM_SIZE] * gpu_num
    weighted_req_rate = [0.0] * gpu_num

    # Assign each model to the GPU that minimizes the projected maximum KVPR
    for model in sorted_models:
        base = [(weighted_req_rate[i] / shared_kv[i]) if shared_kv[i] > 1e-9 else float('inf') for i in range(gpu_num)]
        best_idx, best_max, best_rem = None, float('inf'), -1.0

        for i in range(gpu_num):
            if model.model_size <= shared_kv[i]:
                rem = shared_kv[i] - model.model_size
                proj_kvpr_i = (weighted_req_rate[i] + model.req_rate / model.slo) / rem if rem > 1e-9 else float('inf')
                other_max = max(base[:i] + base[i+1:]) if gpu_num > 1 else 0.0
                proj_max = max(proj_kvpr_i, other_max)
                if proj_max < best_max or (proj_max == best_max and rem > best_rem):
                    best_idx, best_max, best_rem = i, proj_max, rem

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. Remaining per-GPU memory: {shared_kv}"
            )

        placement[best_idx].append(model)
        weighted_req_rate[best_idx] += model.req_rate / model.slo
        shared_kv[best_idx] -= model.model_size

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
