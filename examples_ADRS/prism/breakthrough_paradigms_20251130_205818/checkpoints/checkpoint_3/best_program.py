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
    # Greedy lookahead: place to minimize the resulting global max KVPR
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    rem_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
    load = [0.0 for _ in range(gpu_num)]  # sum of r_j/s_j per GPU

    def kvpr(i):
        return load[i] / rem_mem[i] if rem_mem[i] > 0 else float('inf')

    for model in sorted_models:
        r_over_s = model.req_rate / model.slo
        best_gpu = None
        best_key = (float('inf'), float('inf'), float('inf'))
        current_k = [kvpr(i) for i in range(gpu_num)]

        for i in range(gpu_num):
            if model.model_size <= rem_mem[i]:
                new_mem = rem_mem[i] - model.model_size
                new_load = load[i] + r_over_s
                new_kv = (new_load / new_mem) if new_mem > 0 else float('inf')
                max_other = max((current_k[j] for j in range(gpu_num) if j != i), default=0.0)
                new_max = new_kv if new_kv > max_other else max_other
                key = (new_max, new_kv, -new_mem)
                if key < best_key:
                    best_key = key
                    best_gpu = i

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_gpu].append(model)
        load[best_gpu] += r_over_s
        rem_mem[best_gpu] -= model.model_size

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
