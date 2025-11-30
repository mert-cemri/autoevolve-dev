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
    # Sort by pressure contribution r_j/s_j descending
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)

    # Initialize per-GPU state
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    rem_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]  # remaining memory per GPU
    load = [0.0 for _ in range(gpu_num)]              # sum of r_j / s_j per GPU

    # Assign each model to the GPU that minimizes the resulting max KVPR
    for model in sorted_models:
        w = model.req_rate / model.slo
        best_idx = None
        best_max_kvpr = float('inf')

        for g in range(gpu_num):
            if model.model_size > rem_mem[g]:
                continue

            # Compute max KVPR across GPUs if we place this model on GPU g
            max_k = 0.0
            for h in range(gpu_num):
                num = load[h] + (w if h == g else 0.0)
                den = rem_mem[h] - (model.model_size if h == g else 0.0)
                kv = float('inf') if den <= 0 else (num / den)
                if kv > max_k:
                    max_k = kv

            # Tie-break by preferring more remaining memory after placement
            if (max_k < best_max_kvpr) or (
                max_k == best_max_kvpr and (best_idx is None or rem_mem[g] - model.model_size > rem_mem[best_idx] - model.model_size)
            ):
                best_max_kvpr = max_k
                best_idx = g

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_idx].append(model)
        load[best_idx] += w
        rem_mem[best_idx] -= model.model_size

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
