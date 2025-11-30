GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    """

    # Sort by worst-case impact if placed alone: (r/slo) / (GPU_MEM - size)
    # Higher impact first to make globally careful decisions early.
    sorted_models = sorted(
        models,
        key=lambda m: (m.req_rate / m.slo) / max(GPU_MEM_SIZE - m.model_size, 1e-9),
        reverse=True,
    )

    # Per-GPU states
    placement = {i: [] for i in range(gpu_num)}
    rem_mem = [GPU_MEM_SIZE] * gpu_num
    weighted = [0.0] * gpu_num
    current_kvpr = [0.0] * gpu_num  # weighted[i] / rem_mem[i] (inf if rem_mem == 0)

    for model in sorted_models:
        s = model.model_size
        w = model.req_rate / model.slo

        best_idx = None
        best_max = float('inf')
        best_new_kv = float('inf')
        best_new_rem = -1

        for i in range(gpu_num):
            if s <= rem_mem[i]:
                new_rem = rem_mem[i] - s
                new_kv = (weighted[i] + w) / new_rem if new_rem > 0 else float('inf')

                # Compute max KVPR across GPUs if we assign to GPU i
                temp_max = new_kv
                for j in range(gpu_num):
                    if j == i:
                        continue
                    if current_kvpr[j] > temp_max:
                        temp_max = current_kvpr[j]

                # Choose the assignment that minimizes the resulting global max KVPR.
                # Tie-break: smaller new_kv on the chosen GPU, then larger remaining mem.
                if (temp_max < best_max or
                    (temp_max == best_max and (new_kv < best_new_kv or
                                               (new_kv == best_new_kv and new_rem > best_new_rem)))):
                    best_max = temp_max
                    best_idx = i
                    best_new_kv = new_kv
                    best_new_rem = new_rem

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_idx].append(model)
        rem_mem[best_idx] -= s
        weighted[best_idx] += w
        current_kvpr[best_idx] = (weighted[best_idx] / rem_mem[best_idx]) if rem_mem[best_idx] > 0 else float('inf')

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
