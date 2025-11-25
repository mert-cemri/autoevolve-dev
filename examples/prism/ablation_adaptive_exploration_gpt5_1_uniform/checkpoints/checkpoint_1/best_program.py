GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    """
    # Sort by impact: high (req_rate/slo) then larger models
    models = sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)

    placement = {i: [] for i in range(gpu_num)}
    rem = [GPU_MEM_SIZE] * gpu_num  # remaining memory
    wrr = [0.0] * gpu_num           # sum of r_j / s_j

    def kv(i):
        return wrr[i] / max(rem[i], 1e-9)

    for m in models:
        r_over_s = m.req_rate / m.slo
        best_i, best_val = None, float("inf")

        for i in range(gpu_num):
            if m.model_size <= rem[i]:
                new_den = max(rem[i] - m.model_size, 1e-9)
                new_kvi = (wrr[i] + r_over_s) / new_den

                other_max = 0.0
                for j in range(gpu_num):
                    if j == i:
                        continue
                    v = kv(j)
                    if v > other_max:
                        other_max = v

                global_max = new_kvi if new_kvi > other_max else other_max
                if global_max < best_val:
                    best_val, best_i = global_max, i

        if best_i is None:
            raise ValueError("No feasible placement")

        placement[best_i].append(m)
        wrr[best_i] += r_over_s
        rem[best_i] -= m.model_size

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
