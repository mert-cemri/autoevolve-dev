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
    # Sort by impact: prioritize high r_j/s_j, then larger model size
    sorted_models = sorted(models, key=lambda m: ((m.req_rate / m.slo), m.model_size), reverse=True)

    # Initialize per-GPU state
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    rem_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]  # remaining memory per GPU
    load = [0.0 for _ in range(gpu_num)]              # sum of r_j / s_j per GPU

    def kv_after(l, r):
        return float('inf') if r <= 0 else (l / r)

    # Greedy assignment minimizing the resulting max KVPR at each step
    for model in sorted_models:
        w = model.req_rate / model.slo
        s = model.model_size
        best_idx = None
        best_max_kvpr = float('inf')
        best_local = float('inf')

        for g in range(gpu_num):
            if s > rem_mem[g]:
                continue

            max_k = 0.0
            local_k = 0.0
            for h in range(gpu_num):
                num = load[h] + (w if h == g else 0.0)
                den = rem_mem[h] - (s if h == g else 0.0)
                kv = kv_after(num, den)
                if h == g:
                    local_k = kv
                if kv > max_k:
                    max_k = kv

            # Tie-break by preferring lower local KVPR on target GPU
            if (max_k < best_max_kvpr) or (max_k == best_max_kvpr and local_k < best_local):
                best_max_kvpr = max_k
                best_local = local_k
                best_idx = g

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem_mem}"
            )

        placement[best_idx].append(model)
        load[best_idx] += w
        rem_mem[best_idx] -= s

    # Local improvement: move models off the most pressured GPU when it helps
    def compute_kvprs():
        return [kv_after(load[g], rem_mem[g]) for g in range(gpu_num)]

    kvprs = compute_kvprs()
    for _ in range(100):  # small cap keeps runtime tiny
        worst = max(range(gpu_num), key=lambda g: kvprs[g])
        current_max = kvprs[worst]
        improved = False

        # Try moving a single model from the worst GPU to another GPU
        for m in list(placement[worst]):
            w = m.req_rate / m.slo
            s = m.model_size
            for j in range(gpu_num):
                if j == worst or s > rem_mem[j]:
                    continue
                new_load_w = load[worst] - w
                new_mem_w = rem_mem[worst] + s
                new_load_j = load[j] + w
                new_mem_j = rem_mem[j] - s
                if new_mem_j <= 0:
                    continue

                kv_w = kv_after(new_load_w, new_mem_w)
                kv_j = kv_after(new_load_j, new_mem_j)
                new_max = max(kv_w, kv_j)
                for k in range(gpu_num):
                    if k != worst and k != j and kvprs[k] > new_max:
                        new_max = kvprs[k]

                if new_max + 1e-12 < current_max:
                    placement[worst].remove(m)
                    placement[j].append(m)
                    load[worst], rem_mem[worst] = new_load_w, new_mem_w
                    load[j], rem_mem[j] = new_load_j, new_mem_j
                    kvprs[worst], kvprs[j] = kv_w, kv_j
                    current_max = max(kvprs)
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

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
