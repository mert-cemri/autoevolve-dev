GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Place models to minimize the resulting max KVPR while fitting memory.
    """
    M = GPU_MEM_SIZE
    # Prioritize models with highest standalone KVPR impact
    sorted_models = sorted(
        models,
        key=lambda m: (m.req_rate / m.slo) / max(M - m.model_size, 1e-9),
        reverse=True,
    )
    placement = {i: [] for i in range(gpu_num)}
    mem = [M] * gpu_num
    load = [0.0] * gpu_num  # sum(req_rate/slo) per GPU

    for m in sorted_models:
        a = m.req_rate / m.slo
        cur = [(load[i] / mem[i]) if mem[i] > 0 else float("inf") for i in range(gpu_num)]
        best = None
        best_val = float("inf")

        for i in range(gpu_num):
            if m.model_size <= mem[i] and mem[i] > 0:
                den = mem[i] - m.model_size
                new_k = (load[i] + a) / den if den > 0 else float("inf")
                mo = max(cur[:i] + cur[i + 1:]) if gpu_num > 1 else 0.0
                cand = new_k if new_k > mo else mo
                if cand < best_val:
                    best_val = cand
                    best = i

        if best is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. Remaining per-GPU memory: {mem}"
            )

        placement[best].append(m)
        load[best] += a
        mem[best] -= m.model_size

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
