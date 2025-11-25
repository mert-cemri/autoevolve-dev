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
    # Place most pressure-dense and larger models first
    sorted_models = sorted(models, key=lambda m: ((m.req_rate / m.slo), m.model_size), reverse=True)

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    remaining_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
    wr_sum = [0.0 for _ in range(gpu_num)]  # sum of r_j / s_j per GPU

    def kvpr(idx):
        rem = remaining_mem[idx]
        return (wr_sum[idx] / rem) if rem > 0 else float('inf')

    for model in sorted_models:
        add = model.req_rate / model.slo
        best_idx = None
        best_max_kvpr = float('inf')
        current_kvpr = [kvpr(i) for i in range(gpu_num)]

        # Minimize the resulting global max KVPR after placing this model
        for gpu_id in range(gpu_num):
            if model.model_size <= remaining_mem[gpu_id] and remaining_mem[gpu_id] > 0:
                rem_after = remaining_mem[gpu_id] - model.model_size
                wr_after = wr_sum[gpu_id] + add
                new_k = (wr_after / rem_after) if rem_after > 0 else float('inf')

                candidate_max = new_k
                for j in range(gpu_num):
                    if j != gpu_id and current_kvpr[j] > candidate_max:
                        candidate_max = current_kvpr[j]

                if candidate_max < best_max_kvpr:
                    best_max_kvpr = candidate_max
                    best_idx = gpu_id

        if best_idx is None:
            # Fall back: choose any fitting GPU (prefer most remaining memory)
            fallback = None
            most_rem = -1
            for gpu_id in range(gpu_num):
                if model.model_size <= remaining_mem[gpu_id] and remaining_mem[gpu_id] > most_rem:
                    most_rem = remaining_mem[gpu_id]
                    fallback = gpu_id
            if fallback is None:
                raise ValueError(
                    f"Unable to place model of size {model.model_size} GB on any GPU. "
                    f"Remaining per-GPU memory: {remaining_mem}"
                )
            best_idx = fallback

        placement[best_idx].append(model)
        wr_sum[best_idx] += add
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
