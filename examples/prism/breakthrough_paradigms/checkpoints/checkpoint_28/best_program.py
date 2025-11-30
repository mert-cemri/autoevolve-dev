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
    import numpy as np

    def kv_after(l, r):
        return float('inf') if r <= 0 else (l / r)

    def greedy_given_order(order):
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        rem_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
        load = [0.0 for _ in range(gpu_num)]

        for model in order:
            w = model.req_rate / model.slo
            s = model.model_size
            best_idx = None
            best_max = float('inf')
            best_local = float('inf')
            best_mem_left = -1.0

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

                new_mem = rem_mem[g] - s
                if (max_k < best_max or
                    (max_k == best_max and (local_k < best_local or
                                            (local_k == best_local and new_mem > best_mem_left)))):
                    best_max = max_k
                    best_local = local_k
                    best_idx = g
                    best_mem_left = new_mem

            if best_idx is None:
                return None, float('inf')

            placement[best_idx].append(model)
            load[best_idx] += w
            rem_mem[best_idx] -= s

        # Local improvement: light pass to reduce worst KVPR
        kvprs = [kv_after(load[g], rem_mem[g]) for g in range(gpu_num)]
        for _ in range(50):
            worst = max(range(gpu_num), key=lambda g: kvprs[g])
            current_max = kvprs[worst]
            improved = False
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
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break

        max_k = max(kvprs) if gpu_num > 0 else 0.0
        return placement, max_k

    # Baseline deterministic order: sort by impact (r/s, then size)
    base_order = sorted(models, key=lambda m: ((m.req_rate / m.slo), m.model_size), reverse=True)
    best_placement, best_obj = greedy_given_order(base_order)

    # Multi-start randomized greedy using numpy.random.permutation
    np.random.seed(0)  # fixed seed for reproducibility
    n = len(models)
    restarts = 24 if n <= 40 else 32
    for _ in range(restarts):
        perm = np.random.permutation(n)
        random_order = [models[i] for i in perm]
        pl, obj = greedy_given_order(random_order)
        if obj < best_obj:
            best_placement, best_obj = pl, obj

    if best_placement is None:
        # Fallback to baseline; if it fails, raise an informative error
        pl, obj = greedy_given_order(base_order)
        if pl is None:
            raise ValueError("Unable to place models on available GPUs with given memory.")
        best_placement = pl

    return best_placement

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
