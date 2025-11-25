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
    if gpu_num <= 0:
        return {}

    def greedy(order, allow_equal=False):
        placement = {i: [] for i in range(gpu_num)}
        M = [GPU_MEM_SIZE] * gpu_num  # remaining memory
        R = [0.0] * gpu_num           # sum of r/s on each GPU

        for model in order:
            a = (model.req_rate / model.slo) if model.slo != 0 else float('inf')
            s = model.model_size
            best_i, best_score, best_mem_left = None, float('inf'), -1.0

            for i in range(gpu_num):
                if s <= M[i] and (M[i] - s > 0 or allow_equal):
                    newM = M[i] - s
                    newR = R[i] + a

                    # Compute resulting global max KVPR if we place on GPU i
                    maxv = 0.0
                    for j in range(gpu_num):
                        denom = newM if j == i else M[j]
                        if denom <= 0:
                            maxv = float('inf'); break
                        numer = newR if j == i else R[j]
                        v = numer / denom
                        if v > maxv:
                            maxv = v

                    # Tie-break: prefer more remaining memory on chosen GPU
                    if maxv < best_score or (maxv == best_score and newM > best_mem_left):
                        best_score, best_i, best_mem_left = maxv, i, newM

            if best_i is None:
                return None, None, None

            placement[best_i].append(model)
            R[best_i] += a
            M[best_i] -= s

        return placement, R, M

    def eval_max(R, M):
        mx = 0.0
        for r, m in zip(R, M):
            if m <= 0:
                return float('inf')
            v = r / m
            if v > mx:
                mx = v
        return mx

    # Multiple orderings to explore different packings
    def safe_div(x, y):
        return x / y if y != 0 else float('inf')

    orders = [
        sorted(models, key=lambda m: safe_div(m.req_rate, m.slo), reverse=True),
        sorted(models, key=lambda m: safe_div(safe_div(m.req_rate, m.slo),
                                              (m.model_size if m.model_size > 0 else 1e-9)), reverse=True),
        sorted(models, key=lambda m: m.model_size, reverse=True),
        sorted(models, key=lambda m: m.model_size),
    ]

    best_placement, best_score = None, float('inf')

    # First try avoiding zero remaining memory, then relax if needed
    for allow_equal in (False, True):
        for order in orders:
            placement, R, M = greedy(order, allow_equal=allow_equal)
            if placement is None:
                continue
            score = eval_max(R, M)
            if score < best_score:
                best_score, best_placement = score, placement
        if best_placement is not None:
            return best_placement

    # If we reach here, placement is impossible under memory constraints
    raise ValueError("Unable to place all models within GPU memory.")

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
