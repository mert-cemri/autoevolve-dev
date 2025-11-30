GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    # Lookahead greedy: for each model, choose GPU that minimizes the resulting max KVPR
    placement = {i: [] for i in range(gpu_num)}
    rem = [GPU_MEM_SIZE]*gpu_num
    wr = [0.0]*gpu_num  # sum of req_rate/slo per GPU
    # Place harder models first: higher r/s, then larger size
    order = sorted(models, key=lambda m: (m.req_rate/m.slo, m.model_size), reverse=True)

    for m in order:
        w = m.req_rate / m.slo
        s = m.model_size
        curr = [wr[i]/rem[i] if rem[i] > 0 else float('inf') for i in range(gpu_num)]
        best = None
        best_idx = None
        for i in range(gpu_num):
            if s <= rem[i] and rem[i] > 0:
                r_after = rem[i] - s
                kv_i = (wr[i] + w) / r_after if r_after > 0 else float('inf')
                max_after = kv_i
                for j in range(gpu_num):
                    if j != i and curr[j] > max_after:
                        max_after = curr[j]
                cand = (max_after, kv_i, -r_after, i)  # tie-break: lower kv_i, more rem, smaller idx
                if best is None or cand < best:
                    best = cand
                    best_idx = i
        if best_idx is None:
            raise ValueError(f"Unable to place model of size {s} GB. Remaining: {rem}")
        placement[best_idx].append(m)
        wr[best_idx] += w
        rem[best_idx] -= s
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
