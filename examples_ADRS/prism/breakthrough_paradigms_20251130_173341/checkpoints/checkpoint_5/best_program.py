GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Greedy placement minimizing the resulting global max-KVPR after each assignment.
    """
    # Sort by pressure, tie-break by size (place impactful models first)
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    rem = [GPU_MEM_SIZE for _ in range(gpu_num)]   # remaining memory
    load = [0.0 for _ in range(gpu_num)]           # sum of r_j / s_j per GPU

    for model in sorted_models:
        delta = model.req_rate / model.slo
        best_idx, best_cost = None, float('inf')

        # Choose GPU that minimizes the global max KVPR after placing this model
        for gpu_id in range(gpu_num):
            if model.model_size <= rem[gpu_id] and rem[gpu_id] > 0:
                new_rem = rem[gpu_id] - model.model_size
                if new_rem <= 0:
                    continue  # avoid zero denominator
                max_kvpr = 0.0
                for j in range(gpu_num):
                    if j == gpu_id:
                        denom = new_rem
                        num = load[j] + delta
                    else:
                        denom = rem[j]
                        num = load[j]
                    kv = float('inf') if denom <= 0 else (num / denom)
                    if kv > max_kvpr:
                        max_kvpr = kv
                if max_kvpr < best_cost:
                    best_cost = max_kvpr
                    best_idx = gpu_id

        # Fallback: if all safe placements would exhaust memory, pick the most spacious fitting GPU
        if best_idx is None:
            fallback, most_mem = None, -1
            for gpu_id in range(gpu_num):
                if model.model_size <= rem[gpu_id] and rem[gpu_id] > most_mem:
                    most_mem = rem[gpu_id]
                    fallback = gpu_id
            if fallback is None:
                raise ValueError(
                    f"Unable to place model of size {model.model_size} GB on any GPU. "
                    f"Remaining per-GPU memory: {rem}"
                )
            best_idx = fallback

        placement[best_idx].append(model)
        load[best_idx] += delta
        rem[best_idx] -= model.model_size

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
