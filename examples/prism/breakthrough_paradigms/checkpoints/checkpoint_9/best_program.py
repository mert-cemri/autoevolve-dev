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
    EPS = 1e-9

    # Sort models by intrinsic KVPR impact on an empty GPU: (r/s) / (GPU_MEM_SIZE - size)
    def impact(m):
        return (m.req_rate / m.slo) / max(GPU_MEM_SIZE - m.model_size, EPS)
    sorted_models = sorted(models, key=impact, reverse=True)

    # Initialize per-GPU states
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    remaining_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
    weighted_rate = [0.0 for _ in range(gpu_num)]

    # Assign each model to the GPU that minimizes resulting KVPR after placement
    for model in sorted_models:
        best_idx = None
        best_score = float('inf')
        contrib = model.req_rate / model.slo

        for gpu_id in range(gpu_num):
            if model.model_size <= remaining_mem[gpu_id]:
                new_wr = weighted_rate[gpu_id] + contrib
                new_mem = max(remaining_mem[gpu_id] - model.model_size, EPS)
                score = new_wr / new_mem
                if score < best_score:
                    best_score = score
                    best_idx = gpu_id

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {remaining_mem}"
            )

        placement[best_idx].append(model)
        weighted_rate[best_idx] += contrib
        remaining_mem[best_idx] -= model.model_size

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
