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
        raise ValueError("gpu_num must be positive")

    # Early return for trivial case
    if not models:
        return {gpu_id: [] for gpu_id in range(gpu_num)}

    M = float(GPU_MEM_SIZE)
    eps = 1e-12

    # Precompute per-model stats
    # a_i = r_j / s_j, b_i = model_size
    a_by_id = {}
    b_by_id = {}
    for m in models:
        b = float(m.model_size)
        if b > M:
            # Construct remaining memory list for message compatibility
            shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {shared_kv}"
            )
        a_by_id[id(m)] = float(m.req_rate) / float(m.slo) if m.slo != 0 else float('inf')
        b_by_id[id(m)] = b

    # Initialize placement and per-GPU states
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    shared_kv = [M for _ in range(gpu_num)]  # remaining memory per GPU
    weighted_req_rate = [0.0 for _ in range(gpu_num)]  # sum of a_i per GPU

    # Initial placement: memory-aware with projected KVPR heuristic
    # Sort by decreasing size, tie-break on decreasing a_i
    init_order = sorted(
        models,
        key=lambda m: (a_by_id[id(m)]/max(eps, b_by_id[id(m)]), b_by_id[id(m)]),
        reverse=True
    )

    for model in init_order:
        a = a_by_id[id(model)]
        b = b_by_id[id(model)]

        # Current per-GPU KVPRs
        kvprs = [weighted_req_rate[i] / max(eps, shared_kv[i]) for i in range(gpu_num)]
        if gpu_num > 1:
            max1 = -1.0
            max2 = -1.0
            idx1 = -1
            for i in range(gpu_num):
                v = kvprs[i]
                if v > max1:
                    max2 = max1
                    max1 = v
                    idx1 = i
                elif v > max2:
                    max2 = v
        else:
            max1 = kvprs[0]
            max2 = 0.0
            idx1 = 0

        best_gpu = None
        best_obj = float('inf')
        best_proj = float('inf')

        for gpu_id in range(gpu_num):
            if shared_kv[gpu_id] >= b:
                proj_den = max(eps, shared_kv[gpu_id] - b)
                proj_kvpr = (weighted_req_rate[gpu_id] + a) / proj_den
                others_max = max1 if gpu_id != idx1 else max2
                new_max = max(proj_kvpr, others_max)
                # Minimize resulting global max KVPR; tie-break by smaller proj_kvpr then larger remaining memory
                if (new_max < best_obj or
                    (new_max == best_obj and (proj_kvpr < best_proj or
                                              (proj_kvpr == best_proj and (shared_kv[gpu_id] - b) > (shared_kv[best_gpu] - b if best_gpu is not None else -1))))):
                    best_obj = new_max
                    best_proj = proj_kvpr
                    best_gpu = gpu_id

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {[int(x) if float(int(x)) == x else x for x in shared_kv]}"
            )

        placement[best_gpu].append(model)
        weighted_req_rate[best_gpu] += a
        shared_kv[best_gpu] -= b

    # Local search improvement: greedy relocate from worst-KVPR GPU
    def kvpr_list():
        return [weighted_req_rate[i] / max(eps, shared_kv[i]) for i in range(gpu_num)]

    # Build quick access lists per GPU for deterministic iteration
    max_iters = max(10 * len(models), 1_000)
    for _ in range(max_iters):
        kvprs = kvpr_list()
        src = max(range(gpu_num), key=lambda i: (kvprs[i], -shared_kv[i]))
        current_max = kvprs[src]

        # Try single-item moves first
        best_move = None
        best_obj = current_max

        # Order models by descending a_i to try moving "heavier" models first
        src_models = sorted(placement[src], key=lambda m: (a_by_id[id(m)], b_by_id[id(m)]), reverse=True)

        # Unused precompute removed

        for m in src_models:
            a_m = a_by_id[id(m)]
            b_m = b_by_id[id(m)]
            for dst in range(gpu_num):
                if dst == src:
                    continue
                if shared_kv[dst] >= b_m:
                    # Predict new kvprs for src and dst
                    new_src_kvpr = (max(0.0, weighted_req_rate[src] - a_m)) / max(eps, shared_kv[src] + b_m)
                    new_dst_kvpr = (weighted_req_rate[dst] + a_m) / max(eps, shared_kv[dst] - b_m)

                    # Max KVPR among others remains the same, but if dst was part of others, exclude it
                    if gpu_num > 2:
                        others_except_dst = max(
                            kvprs[j] for j in range(gpu_num) if j != src and j != dst
                        )
                        new_max = max(new_src_kvpr, new_dst_kvpr, others_except_dst)
                    elif gpu_num == 2:
                        new_max = max(new_src_kvpr, new_dst_kvpr)
                    else:
                        new_max = max(new_src_kvpr, new_dst_kvpr)

                    if new_max + 1e-15 < best_obj:
                        best_obj = new_max
                        best_move = ("move", m, src, dst)

        if best_move is not None:
            # Apply the best move
            _, m, s, d = best_move
            a_m = a_by_id[id(m)]
            b_m = b_by_id[id(m)]
            placement[s].remove(m)
            placement[d].append(m)
            weighted_req_rate[s] -= a_m
            weighted_req_rate[d] += a_m
            shared_kv[s] += b_m
            shared_kv[d] -= b_m
            continue

        # Try swaps if no single move improves
        best_swap = None
        best_obj = current_max
        improved = False

        for dst in range(gpu_num):
            if dst == src:
                continue
            if not placement[dst]:
                continue

            # Sort src descending by a_i, dst ascending by a_i to explore promising swaps
            src_models = sorted(placement[src], key=lambda m: (a_by_id[id(m)], b_by_id[id(m)]), reverse=True)
            dst_models = sorted(placement[dst], key=lambda m: (a_by_id[id(m)], b_by_id[id(m)]))

            for m_s in src_models:
                a_s = a_by_id[id(m_s)]
                b_s = b_by_id[id(m_s)]
                for m_d in dst_models:
                    a_d = a_by_id[id(m_d)]
                    b_d = b_by_id[id(m_d)]

                    # Check memory feasibility for swap
                    if shared_kv[src] + b_s - b_d < -eps:
                        continue
                    if shared_kv[dst] + b_d - b_s < -eps:
                        continue

                    # Predict new kvprs for src and dst
                    new_wr_src = weighted_req_rate[src] - a_s + a_d
                    new_wr_dst = weighted_req_rate[dst] - a_d + a_s
                    new_mem_src = shared_kv[src] + b_s - b_d
                    new_mem_dst = shared_kv[dst] + b_d - b_s

                    new_src_kvpr = new_wr_src / max(eps, new_mem_src)
                    new_dst_kvpr = new_wr_dst / max(eps, new_mem_dst)

                    # Max over others
                    if gpu_num > 2:
                        others_except = max(
                            kvprs[j] for j in range(gpu_num) if j != src and j != dst
                        )
                        new_max = max(new_src_kvpr, new_dst_kvpr, others_except)
                    elif gpu_num == 2:
                        new_max = max(new_src_kvpr, new_dst_kvpr)
                    else:
                        new_max = max(new_src_kvpr, new_dst_kvpr)

                    if new_max + 1e-15 < best_obj:
                        best_obj = new_max
                        best_swap = ("swap", m_s, m_d, src, dst)
                        improved = True

        if improved and best_swap is not None:
            _, m_s, m_d, s, d = best_swap
            a_s = a_by_id[id(m_s)]
            b_s = b_by_id[id(m_s)]
            a_d = a_by_id[id(m_d)]
            b_d = b_by_id[id(m_d)]

            # Apply swap
            placement[s].remove(m_s)
            placement[d].remove(m_d)
            placement[s].append(m_d)
            placement[d].append(m_s)

            weighted_req_rate[s] = weighted_req_rate[s] - a_s + a_d
            weighted_req_rate[d] = weighted_req_rate[d] - a_d + a_s
            shared_kv[s] = shared_kv[s] + b_s - b_d
            shared_kv[d] = shared_kv[d] + b_d - b_s
            continue

        # No improving moves or swaps found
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