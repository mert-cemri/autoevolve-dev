GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    Uses a greedy global-minimax assignment with a small local-improvement pass.
    """
    eps = 1e-9

    # Order models by how harmful they are on an empty GPU: w/(GPU_MEM_SIZE - size)
    def w_of(m): return m.req_rate / m.slo
    def harm(m): return w_of(m) / max(GPU_MEM_SIZE - m.model_size, eps)
    sorted_models = sorted(models, key=lambda m: (harm(m), m.model_size, w_of(m)), reverse=True)

    # Per-GPU state
    placement = {i: [] for i in range(gpu_num)}
    free = [GPU_MEM_SIZE] * gpu_num             # remaining memory
    load = [0.0] * gpu_num                      # sum of r_j / s_j

    # Greedy assignment minimizing the resulting global max KVPR
    for m in sorted_models:
        w, s = w_of(m), m.model_size
        best_idx, best_max, best_local, best_free_after = None, float('inf'), float('inf'), -1.0
        for i in range(gpu_num):
            if s <= free[i]:
                new_free = free[i] - s
                cand_max = 0.0
                for j in range(gpu_num):
                    if j == i:
                        kv = (load[j] + w) / max(new_free, eps)
                    else:
                        kv = load[j] / max(free[j], eps)
                    if kv > cand_max: cand_max = kv
                local_kv = (load[i] + w) / max(new_free, eps)
                if (cand_max < best_max or
                    (cand_max == best_max and (local_kv < best_local or
                                               (local_kv == best_local and new_free > best_free_after)))):
                    best_max, best_idx, best_local, best_free_after = cand_max, i, local_kv, new_free

        if best_idx is None:
            raise ValueError(f"Unable to place model of size {s} GB on any GPU. Remaining per-GPU memory: {free}")

        placement[best_idx].append(m)
        load[best_idx] += w
        free[best_idx] -= s

    # Local improvement: move a model off the worst GPU if it reduces the global max KVPR
    def kvprs():
        return [load[i] / max(free[i], eps) for i in range(gpu_num)]

    for _ in range(len(models) * 2):
        kv = kvprs()
        worst = max(range(gpu_num), key=lambda i: kv[i])
        worst_kv = kv[worst]
        improved = False
        for m in sorted(placement[worst], key=lambda x: w_of(x), reverse=True):
            w, s = w_of(m), m.model_size
            for i in range(gpu_num):
                if i == worst or s > free[i]: continue
                new_free_i = free[i] - s
                new_free_w = free[worst] + s
                new_load_i = load[i] + w
                new_load_w = load[worst] - w
                cand_max = 0.0
                for j in range(gpu_num):
                    if j == i:
                        kvj = new_load_i / max(new_free_i, eps)
                    elif j == worst:
                        kvj = new_load_w / max(new_free_w, eps)
                    else:
                        kvj = load[j] / max(free[j], eps)
                    if kvj > cand_max: cand_max = kvj
                if cand_max + 1e-12 < worst_kv:
                    placement[worst].remove(m); placement[i].append(m)
                    free[worst] += s; load[worst] -= w
                    free[i] -= s; load[i] += w
                    improved = True
                    break
            if improved: break
        if not improved: break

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
