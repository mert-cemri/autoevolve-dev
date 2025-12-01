GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs
    using a two-phase approach: memory-centric initial packing followed by
    local search (move/swap) to reduce the maximum KVPR.

    Args:
        gpu_num: Number of GPUs
        models: List of models to place

    Returns:
        A placement of models to GPUs
    """

    if gpu_num <= 0:
        return {}

    # Helper functions
    def m_weight(m):
        return m.req_rate / m.slo

    def kvpr(w, mem):
        if mem <= 0:
            return float('inf') if w > 0 else 0.0
        return w / mem

    # Initialize per-GPU states
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    remaining_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
    wr_sum = [0.0 for _ in range(gpu_num)]

    # Phase 1: Initial placement using memory-centric best-fit decreasing by size
    # Sort by model size descending (primary) and lower weight (secondary)
    sorted_models = sorted(models, key=lambda m: (-m.model_size, m_weight(m)))

    for model in sorted_models:
        # Choose GPU with most remaining memory that can fit the model,
        # tie-break by lowest current weighted load, then by GPU id.
        candidates = [
            (remaining_mem[g], wr_sum[g], g)
            for g in range(gpu_num)
            if model.model_size <= remaining_mem[g]
        ]
        if not candidates:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {remaining_mem}"
            )
        # Sort by: most remaining memory desc, lowest weighted load asc, lowest gpu id asc
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
        best_gpu = candidates[0][2]

        placement[best_gpu].append(model)
        remaining_mem[best_gpu] -= model.model_size
        wr_sum[best_gpu] += m_weight(model)

    # Phase 2: Local search optimization to reduce max KVPR
    def current_kvprs():
        return [kvpr(wr_sum[i], remaining_mem[i]) for i in range(gpu_num)]

    def global_max_kvpr_excluding(i, j):
        # Max kvpr over GPUs excluding i and j
        mx = 0.0
        for k in range(gpu_num):
            if k == i or k == j:
                continue
            r = kvpr(wr_sum[k], remaining_mem[k])
            if r > mx:
                mx = r
        return mx

    max_iters = max(50, len(models) * 5)
    eps = 1e-12

    for _ in range(max_iters):
        kvprs = current_kvprs()
        worst_idx = max(range(gpu_num), key=lambda i: kvprs[i])
        current_max = kvprs[worst_idx]
        improved = False
        best_move = None  # ('move', model, src, dst, new_max)
        best_swap = None  # ('swap', m1, m2, i, j, new_max)

        # Try moving a model off the worst GPU
        # Evaluate moves that strictly reduce the global max KVPR
        for m in placement[worst_idx]:
            mw = m_weight(m)
            ms = m.model_size
            for j in range(gpu_num):
                if j == worst_idx:
                    continue
                if ms <= remaining_mem[j]:
                    # Hypothetical new states
                    new_mem_i = remaining_mem[worst_idx] + ms
                    new_w_i = wr_sum[worst_idx] - mw
                    new_mem_j = remaining_mem[j] - ms
                    new_w_j = wr_sum[j] + mw

                    new_kv_i = kvpr(new_w_i, new_mem_i)
                    new_kv_j = kvpr(new_w_j, new_mem_j)
                    others_max = global_max_kvpr_excluding(worst_idx, j)
                    new_global_max = max(others_max, new_kv_i, new_kv_j)

                    if new_global_max + eps < current_max:
                        if (best_move is None) or (new_global_max < best_move[-1]):
                            best_move = ('move', m, worst_idx, j, new_global_max)

        # If no good move, try swaps between worst GPU and others
        if best_move is None:
            for j in range(gpu_num):
                if j == worst_idx or not placement[worst_idx] or not placement[j]:
                    continue
                # Try all pairs m1 in worst, m2 in j
                for m1 in placement[worst_idx]:
                    mw1 = m_weight(m1)
                    ms1 = m1.model_size
                    for m2 in placement[j]:
                        mw2 = m_weight(m2)
                        ms2 = m2.model_size

                        # Fit check after swap
                        # i gets m2: requires remaining_mem[i] + ms1 >= ms2
                        # j gets m1: requires remaining_mem[j] + ms2 >= ms1
                        if (remaining_mem[worst_idx] + ms1 >= ms2) and (remaining_mem[j] + ms2 >= ms1):
                            new_mem_i = remaining_mem[worst_idx] + ms1 - ms2
                            new_w_i = wr_sum[worst_idx] - mw1 + mw2
                            new_mem_j = remaining_mem[j] + ms2 - ms1
                            new_w_j = wr_sum[j] - mw2 + mw1

                            new_kv_i = kvpr(new_w_i, new_mem_i)
                            new_kv_j = kvpr(new_w_j, new_mem_j)
                            others_max = global_max_kvpr_excluding(worst_idx, j)
                            new_global_max = max(others_max, new_kv_i, new_kv_j)

                            if new_global_max + eps < current_max:
                                if (best_swap is None) or (new_global_max < best_swap[-1]):
                                    best_swap = ('swap', m1, m2, worst_idx, j, new_global_max)

        # Apply the best found operation if any
        if best_move is not None and (best_swap is None or best_move[-1] <= best_swap[-1]):
            _, m, src, dst, _ = best_move
            # Update placement and states
            placement[src].remove(m)
            placement[dst].append(m)
            remaining_mem[src] += m.model_size
            wr_sum[src] -= m_weight(m)
            remaining_mem[dst] -= m.model_size
            wr_sum[dst] += m_weight(m)
            improved = True
        elif best_swap is not None:
            _, m1, m2, i, j, _ = best_swap
            # Update placement and states
            placement[i].remove(m1)
            placement[j].remove(m2)
            placement[i].append(m2)
            placement[j].append(m1)

            # Update i
            remaining_mem[i] += m1.model_size - m2.model_size
            wr_sum[i] += m_weight(m2) - m_weight(m1)
            # Update j
            remaining_mem[j] += m2.model_size - m1.model_size
            wr_sum[j] += m_weight(m1) - m_weight(m2)
            improved = True

        if not improved:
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