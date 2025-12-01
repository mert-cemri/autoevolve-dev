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

    # Helpers
    def weight(m):
        return m.req_rate / m.slo if m.slo != 0 else float('inf')

    def kvpr_value(total_w, rem_mem):
        # KVPR = sum(r_j/s_j) / remaining_mem
        return float('inf') if rem_mem <= 0 else total_w / rem_mem

    def compute_kvpr_list(weighted_req_rate, shared_kv):
        return [kvpr_value(weighted_req_rate[g], shared_kv[g]) for g in range(gpu_num)]

    # Initialize placement and per-GPU states
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]  # remaining memory per GPU
    weighted_req_rate = [0.0 for _ in range(gpu_num)]   # sum of r_j / s_j per GPU

    # Phase 1: Greedy global-minimax placement (minimize projected global max KVPR)
    # Sort by decreasing weight then size, to place impactful models earlier
    sorted_models = sorted(models, key=lambda m: (weight(m), m.model_size), reverse=True)

    for model in sorted_models:
        wj = weight(model)
        sz = model.model_size

        # Current KVPRs before placing this model
        kvprs = compute_kvpr_list(weighted_req_rate, shared_kv)
        # Precompute max and second max among GPUs
        max1 = float('-inf'); idx1 = -1
        max2 = float('-inf')
        for g in range(gpu_num):
            v = kvprs[g]
            if v > max1:
                max2 = max1
                max1, idx1 = v, g
            elif v > max2:
                max2 = v

        best_gpu = None
        best_global = float('inf')
        best_new_local = float('inf')
        best_residual = None

        for g in range(gpu_num):
            if sz <= shared_kv[g]:
                post_mem = shared_kv[g] - sz
                new_local = float('inf') if post_mem <= 0 else (weighted_req_rate[g] + wj) / post_mem
                # Max among other GPUs remains unchanged
                max_others = max1 if g != idx1 else max2
                new_global = max(max_others, new_local)
                residual = post_mem
                # Choose GPU minimizing new_global; tie-break on new_local then tighter fit
                if (new_global < best_global or
                    (new_global == best_global and new_local < best_new_local) or
                    (new_global == best_global and new_local == best_new_local and (best_residual is None or residual < best_residual))):
                    best_global = new_global
                    best_new_local = new_local
                    best_residual = residual
                    best_gpu = g

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {shared_kv}"
            )

        placement[best_gpu].append(model)
        shared_kv[best_gpu] -= sz
        weighted_req_rate[best_gpu] += wj

    # Phase 2: Local search to reduce maximum KVPR via moves and swaps
    def try_improve(placement, weighted_req_rate, shared_kv, max_iters=1000):
        iters = 0
        while iters < max_iters:
            iters += 1
            kvprs = compute_kvpr_list(weighted_req_rate, shared_kv)
            current_max = max(kvprs)
            worst_gpu = max(range(gpu_num), key=lambda g: kvprs[g])
            if not placement[worst_gpu]:
                break

            improved = False
            best_move = None  # (delta, model, src, dst, new_max)

            # Try single-model moves off the worst GPU
            for model in placement[worst_gpu]:
                wj = weight(model)
                sz = model.model_size

                new_src_w = weighted_req_rate[worst_gpu] - wj
                new_src_m = shared_kv[worst_gpu] + sz
                kvpr_src_new = kvpr_value(new_src_w, new_src_m)

                for dst in range(gpu_num):
                    if dst == worst_gpu or sz > shared_kv[dst]:
                        continue
                    new_dst_w = weighted_req_rate[dst] + wj
                    new_dst_m = shared_kv[dst] - sz
                    kvpr_dst_new = kvpr_value(new_dst_w, new_dst_m)

                    # Max KVPR among other GPUs (excluding src and dst)
                    max_others = float('-inf')
                    for g in range(gpu_num):
                        if g == worst_gpu or g == dst:
                            continue
                        if kvprs[g] > max_others:
                            max_others = kvprs[g]

                    new_max = max(kvpr_src_new, kvpr_dst_new, max_others)
                    delta = current_max - new_max
                    if delta > 1e-12 and (best_move is None or delta > best_move[0] or (delta == best_move[0] and new_max < best_move[4])):
                        best_move = (delta, model, worst_gpu, dst, new_max)

            if best_move is not None:
                _, model, src, dst, _ = best_move
                # Apply move
                placement[src].remove(model)
                placement[dst].append(model)
                wj = weight(model); sz = model.model_size
                weighted_req_rate[src] -= wj; shared_kv[src] += sz
                weighted_req_rate[dst] += wj; shared_kv[dst] -= sz
                improved = True

            # If no improving single move, try pairwise swaps between worst and others
            if not improved:
                best_swap = None  # (delta, a, b, src, dst, new_max)
                for a in placement[worst_gpu]:
                    wa = weight(a); sa = a.model_size
                    for dst in range(gpu_num):
                        if dst == worst_gpu or not placement[dst]:
                            continue
                        for b in placement[dst]:
                            wb = weight(b); sb = b.model_size
                            # Check feasibility after swap
                            new_src_m = shared_kv[worst_gpu] + sa - sb
                            new_dst_m = shared_kv[dst] + sb - sa
                            if new_src_m < 0 or new_dst_m < 0:
                                continue
                            new_src_w = weighted_req_rate[worst_gpu] - wa + wb
                            new_dst_w = weighted_req_rate[dst] - wb + wa
                            kvpr_src_new = kvpr_value(new_src_w, new_src_m)
                            kvpr_dst_new = kvpr_value(new_dst_w, new_dst_m)
                            # Max among other GPUs (excluding src and dst)
                            max_others = float('-inf')
                            for g in range(gpu_num):
                                if g == worst_gpu or g == dst:
                                    continue
                                if kvprs[g] > max_others:
                                    max_others = kvprs[g]
                            new_max = max(kvpr_src_new, kvpr_dst_new, max_others)
                            delta = current_max - new_max
                            if delta > 1e-12 and (best_swap is None or delta > best_swap[0] or (delta == best_swap[0] and new_max < best_swap[5])):
                                best_swap = (delta, a, b, worst_gpu, dst, new_max)

                if best_swap is not None:
                    _, a, b, src, dst, _ = best_swap
                    # Apply swap
                    placement[src].remove(a); placement[dst].append(a)
                    placement[dst].remove(b); placement[src].append(b)
                    wa = weight(a); wb = weight(b); sa = a.model_size; sb = b.model_size
                    weighted_req_rate[src] = weighted_req_rate[src] - wa + wb
                    weighted_req_rate[dst] = weighted_req_rate[dst] - wb + wa
                    shared_kv[src] = shared_kv[src] + sa - sb
                    shared_kv[dst] = shared_kv[dst] + sb - sa
                    improved = True

            if not improved:
                break  # no better move or swap found

        return placement

    placement = try_improve(placement, weighted_req_rate, shared_kv, max_iters=max(500, len(models) * gpu_num))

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