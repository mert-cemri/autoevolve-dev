GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Greedy placement that directly minimizes the resulting max-KVPR after each assignment.
    """
    # Sort by pressure contribution (r/s) descending
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)

    placement = {i: [] for i in range(gpu_num)}
    rem = [GPU_MEM_SIZE] * gpu_num            # remaining memory per GPU
    w = [0.0] * gpu_num                       # sum of r/s per GPU
    eps = 1e-9                                # avoid zero division

    for model in sorted_models:
        delta = model.req_rate / model.slo
        best_gpu, best_max, best_local = None, float('inf'), float('inf')

        # current KVPRs of GPUs before placement
        cur = [w[i] / max(rem[i], eps) for i in range(gpu_num)]

        for i in range(gpu_num):
            if model.model_size <= rem[i]:
                new_w = w[i] + delta
                new_rem = rem[i] - model.model_size
                new_kvpr = new_w / max(new_rem, eps)
                # resulting max KVPR across all GPUs if placed on GPU i
                new_max = new_kvpr
                for j in range(gpu_num):
                    if j != i and cur[j] > new_max:
                        new_max = cur[j]

                if (new_max < best_max) or (new_max == best_max and new_kvpr < best_local):
                    best_gpu, best_max, best_local = i, new_max, new_kvpr

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem}"
            )

        placement[best_gpu].append(model)
        w[best_gpu] += delta
        rem[best_gpu] -= model.model_size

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
