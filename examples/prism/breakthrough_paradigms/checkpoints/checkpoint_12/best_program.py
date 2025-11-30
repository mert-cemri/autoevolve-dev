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
    # Greedy lookahead: place models by descending pressure (r/s), then size
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    mem = [GPU_MEM_SIZE for _ in range(gpu_num)]  # remaining memory per GPU
    load = [0.0 for _ in range(gpu_num)]          # sum of r_j / s_j per GPU

    def kv(num, den):
        return num / den if den > 0 else float('inf')

    for model in sorted_models:
        w = model.req_rate / model.slo
        s = model.model_size
        cur_k = [kv(load[g], mem[g]) for g in range(gpu_num)]

        best_idx, best_obj, best_mem_left = None, float('inf'), -1.0
        for g in range(gpu_num):
            if s <= mem[g]:
                nm = mem[g] - s
                cand_g = kv(load[g] + w, nm)
                other_max = max(cur_k[:g] + cur_k[g+1:]) if gpu_num > 1 else 0.0
                candidate = cand_g if cand_g > other_max else other_max
                if candidate < best_obj or (candidate == best_obj and nm > best_mem_left):
                    best_obj, best_idx, best_mem_left = candidate, g, nm

        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. Remaining per-GPU memory: {mem}"
            )

        placement[best_idx].append(model)
        load[best_idx] += w
        mem[best_idx] -= s

    # Local improvement: move models off the most pressured GPU when beneficial
    def global_max():
        return max(kv(load[i], mem[i]) for i in range(gpu_num)) if gpu_num > 0 else 0.0

    improved = True
    max_iters = sum(len(v) for v in placement.values()) * max(1, gpu_num)
    iters = 0
    while improved and iters < max_iters:
        iters += 1
        improved = False
        kvprs = [kv(load[i], mem[i]) for i in range(gpu_num)]
        src = max(range(gpu_num), key=lambda i: kvprs[i]) if gpu_num > 0 else None
        if src is None or not placement[src]:
            break
        current_max = kvprs[src]

        best_move = None
        best_value = current_max
        # Try moving any single model from the most pressured GPU to another GPU
        for m in placement[src]:
            w = m.req_rate / m.slo
            s = m.model_size
            for dst in range(gpu_num):
                if dst == src or s > mem[dst]:
                    continue
                new_max = 0.0
                for i in range(gpu_num):
                    if i == src:
                        den = mem[src] + s
                        num = load[src] - w
                    elif i == dst:
                        den = mem[dst] - s
                        num = load[dst] + w
                    else:
                        den = mem[i]
                        num = load[i]
                    val = float('inf') if den <= 0 else (num / den)
                    if val > new_max:
                        new_max = val
                        # early break if already worse than best found
                if new_max + 1e-12 < best_value:
                    best_value = new_max
                    best_move = (m, dst)

        if best_move is not None:
            m, dst = best_move
            # apply the move
            placement[src].remove(m)
            placement[dst].append(m)
            w = m.req_rate / m.slo
            s = m.model_size
            load[src] -= w
            mem[src] += s
            load[dst] += w
            mem[dst] -= s
            improved = True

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
