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
    def safe_ratio(num, den):
        return num / den if den > 0 else float('inf')

    # Prioritize models that inherently induce higher pressure on an empty GPU
    sorted_models = sorted(
        models,
        key=lambda m: (m.req_rate / m.slo) / max(1e-9, (GPU_MEM_SIZE - m.model_size)),
        reverse=True
    )

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    rem_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
    wr = [0.0 for _ in range(gpu_num)]

    for model in sorted_models:
        a = model.req_rate / model.slo
        b = model.model_size
        best_idx = None
        best_max = float('inf')
        best_self = float('inf')

        curr = [safe_ratio(wr[i], rem_mem[i]) for i in range(gpu_num)]

        for i in range(gpu_num):
            if b <= rem_mem[i] and rem_mem[i] > 0:
                cand_self = safe_ratio(wr[i] + a, rem_mem[i] - b)
                cand_max = cand_self
                for j in range(gpu_num):
                    if j != i and curr[j] > cand_max:
                        cand_max = curr[j]
                if (cand_max < best_max) or (cand_max == best_max and cand_self < best_self) or (cand_max == best_max and cand_self == best_self and rem_mem[i] > (rem_mem[best_idx] if best_idx is not None else -1)):
                    best_max = cand_max
                    best_self = cand_self
                    best_idx = i

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_idx].append(model)
        wr[best_idx] += a
        rem_mem[best_idx] -= b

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
