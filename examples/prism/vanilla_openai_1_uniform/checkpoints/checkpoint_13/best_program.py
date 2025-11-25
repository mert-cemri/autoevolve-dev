GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    """
    def kv(load, free):
        return float('inf') if free <= 0 else load / free

    # Prioritize high request pressure and larger size to avoid bad late placements
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)

    placement = {i: [] for i in range(gpu_num)}
    free = [GPU_MEM_SIZE] * gpu_num
    load = [0.0] * gpu_num

    # Quick infeasibility guard for single oversize models
    for m in sorted_models:
        if m.model_size > GPU_MEM_SIZE:
            raise ValueError(f"Model size {m.model_size} exceeds GPU memory {GPU_MEM_SIZE}")

    # Greedy assignment to minimize resulting global max KVPR
    for m in sorted_models:
        w = m.req_rate / m.slo
        best_idx, best_max, best_free_after = None, float('inf'), -1.0

        for i in range(gpu_num):
            if m.model_size <= free[i]:
                new_free = free[i] - m.model_size
                cand_max = 0.0
                for j in range(gpu_num):
                    kvj = kv(load[j] + w, new_free) if j == i else kv(load[j], free[j])
                    if kvj > cand_max:
                        cand_max = kvj

                if cand_max < best_max or (cand_max == best_max and new_free > best_free_after):
                    best_max, best_idx, best_free_after = cand_max, i, new_free

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. Remaining per-GPU memory: {free}"
            )

        placement[best_idx].append(m)
        load[best_idx] += w
        free[best_idx] -= m.model_size

    # Local refinement: move one model off the worst GPU if it reduces the max KVPR
    def current_max_idx():
        vals = [kv(load[i], free[i]) for i in range(gpu_num)]
        best = max(vals)
        return best, vals.index(best)

    max_before, worst = current_max_idx()
    improved = False
    for m in list(placement[worst]):
        w = m.req_rate / m.slo
        for i in range(gpu_num):
            if i == worst or m.model_size > free[i]:
                continue
            # simulate move
            load[worst] -= w; free[worst] += m.model_size
            load[i] += w; free[i] -= m.model_size
            new_max, _ = current_max_idx()
            if new_max + 1e-12 < max_before:
                placement[worst].remove(m)
                placement[i].append(m)
                max_before = new_max
                improved = True
                break
            # revert
            load[i] -= w; free[i] += m.model_size
            load[worst] += w; free[worst] -= m.model_size
        if improved:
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
