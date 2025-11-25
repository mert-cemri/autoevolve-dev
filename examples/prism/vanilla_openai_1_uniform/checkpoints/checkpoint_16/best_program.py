GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    Tries multiple orderings and chooses the best resulting placement.
    """
    eps = 1e-9

    def greedy(order):
        placement = {i: [] for i in range(gpu_num)}
        free = [GPU_MEM_SIZE] * gpu_num
        load = [0.0] * gpu_num

        for m in order:
            w = m.req_rate / m.slo
            s = m.model_size

            # Current per-GPU KVPRs and top-two maxima for O(g) candidate eval
            kv = [load[i] / max(free[i], eps) for i in range(gpu_num)]
            if gpu_num:
                max1_idx = max(range(gpu_num), key=lambda i: kv[i])
                max1 = kv[max1_idx]
                max2 = max((kv[j] for j in range(gpu_num) if j != max1_idx), default=-float('inf'))
            else:
                max1_idx = -1
                max1 = max2 = -float('inf')

            best_idx, best_val, best_free = None, float('inf'), -1.0
            for i in range(gpu_num):
                if s <= free[i]:
                    new_free = free[i] - s
                    other_max = max2 if i == max1_idx else max1
                    cand = max(other_max, (load[i] + w) / max(new_free, eps))
                    if cand < best_val or (cand == best_val and new_free > best_free):
                        best_val, best_idx, best_free = cand, i, new_free

            if best_idx is None:
                raise ValueError(
                    f"Unable to place model of size {s} GB on any GPU. Remaining per-GPU memory: {free}"
                )

            placement[best_idx].append(m)
            load[best_idx] += w
            free[best_idx] -= s

        final_max = max((load[i] / max(free[i], eps)) for i in range(gpu_num)) if gpu_num else 0.0
        return placement, final_max

    ms = list(models)
    if not ms:
        return {i: [] for i in range(gpu_num)}

    # Try multiple heuristics for ordering
    orders = [
        sorted(ms, key=lambda m: (m.req_rate / m.slo), reverse=True),                         # pressure-first
        sorted(ms, key=lambda m: m.model_size, reverse=True),                                 # size-first
        sorted(ms, key=lambda m: (m.req_rate / m.slo) / max(m.model_size, eps), reverse=True),# pressure per GB
        sorted(ms, key=lambda m: (m.req_rate / m.slo) * m.model_size, reverse=True),          # combined harm
    ]

    best_pl, best_val = None, float('inf')
    for order in orders:
        try:
            pl, val = greedy(order)
        except ValueError:
            continue
        if val < best_val:
            best_pl, best_val = pl, val

    if best_pl is None:  # fallback
        best_pl = greedy(orders[0])[0]

    return best_pl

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
