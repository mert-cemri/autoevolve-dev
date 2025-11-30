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
    EPS = 1e-9
    M = GPU_MEM_SIZE

    # Sort models by their standalone KVPR impact: (r/s) over remaining mem after placing
    sorted_models = sorted(
        models,
        key=lambda m: (m.req_rate / m.slo) / max(M - m.model_size, EPS),
        reverse=True,
    )

    # Initialize per-GPU states
    placement = {i: [] for i in range(gpu_num)}
    mem = [M] * gpu_num                      # remaining memory per GPU
    load = [0.0] * gpu_num                   # sum of r_j / s_j per GPU

    # Greedy min-max assignment: choose GPU minimizing resulting global max KVPR
    for m in sorted_models:
        a = m.req_rate / m.slo
        size = m.model_size

        # Current per-GPU KVPR snapshot
        cur = [(load[i] / mem[i]) if mem[i] > 0 else (float("inf") if load[i] > 0 else 0.0) for i in range(gpu_num)]

        best_gpu = None
        best_val = float("inf")
        best_den = -1.0  # tie-break: prefer leaving more remaining memory

        for i in range(gpu_num):
            if size <= mem[i] and mem[i] > 0:
                den = mem[i] - size
                new_k = (load[i] + a) / den if den > 0 else (float("inf") if load[i] + a > 0 else 0.0)
                # Max KVPR across all GPUs after placing on i
                if gpu_num > 1:
                    # max of others
                    max_others = 0.0
                    for j in range(gpu_num):
                        if j == i:
                            continue
                        if cur[j] > max_others:
                            max_others = cur[j]
                    cand = new_k if new_k > max_others else max_others
                else:
                    cand = new_k
                if (cand < best_val) or (cand == best_val and den > best_den):
                    best_val = cand
                    best_gpu = i
                    best_den = den

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {size} GB on any GPU. Remaining per-GPU memory: {mem}"
            )

        placement[best_gpu].append(m)
        load[best_gpu] += a
        mem[best_gpu] -= size

    # Local improvement: try moving one model off the worst GPU to reduce global max KVPR
    def kvpr(num, den):
        return num / den if den > 0 else (float("inf") if num > 0 else 0.0)

    if gpu_num > 1:
        current_kv = [kvpr(load[i], mem[i]) for i in range(gpu_num)]
        worst = max(range(gpu_num), key=lambda idx: current_kv[idx])
        current_max = current_kv[worst]

        best_move = None
        best_after = current_max

        # Try moving each model from 'worst' to any other GPU
        for m in list(placement[worst]):
            a = m.req_rate / m.slo
            s = m.model_size
            for j in range(gpu_num):
                if j == worst or s > mem[j]:
                    continue
                # Compute KVPR after the hypothetical move
                new_mem_w = mem[worst] + s
                new_load_w = load[worst] - a
                new_mem_j = mem[j] - s
                new_load_j = load[j] + a

                kv_w = kvpr(new_load_w, new_mem_w)
                kv_j = kvpr(new_load_j, new_mem_j)

                # Max KVPR among unchanged GPUs
                max_others = 0.0
                for k in range(gpu_num):
                    if k == worst or k == j:
                        continue
                    if current_kv[k] > max_others:
                        max_others = current_kv[k]

                candidate_max = kv_w
                if kv_j > candidate_max:
                    candidate_max = kv_j
                if max_others > candidate_max:
                    candidate_max = max_others

                if candidate_max + 1e-12 < best_after:
                    best_after = candidate_max
                    best_move = (m, j)

        # Apply the best improving move if any
        if best_move is not None:
            m, j = best_move
            a = m.req_rate / m.slo
            s = m.model_size
            placement[worst].remove(m)
            placement[j].append(m)
            load[worst] -= a
            mem[worst] += s
            load[j] += a
            mem[j] -= s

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
