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
    # Helpers
    def model_weight(m):
        return m.req_rate / m.slo

    def kvpr(weight, rem_mem):
        if rem_mem <= 0:
            return float('inf')
        return weight / rem_mem

    # 1) Best-Fit-Decreasing by memory size for initial feasible placement
    models_sorted = sorted(models, key=lambda m: (m.model_size, -model_weight(m)), reverse=True)

    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]   # remaining memory per GPU
    weighted_req_rate = [0.0 for _ in range(gpu_num)]    # sum of r_j / s_j per GPU
    cur_kvprs = [0.0 for _ in range(gpu_num)]            # current KVPR per GPU

    for model in models_sorted:
        size = model.model_size
        w = model_weight(model)
        best_gpu = None
        best_new_max = float('inf')
        best_pred_kvpr = float('inf')
        best_rem = -1.0
        # Choose GPU that minimizes the resulting global max KVPR
        for gpu_id in range(gpu_num):
            rem = shared_kv[gpu_id] - size
            if rem < 0:
                continue
            pred_k = kvpr(weighted_req_rate[gpu_id] + w, rem)
            # Max KVPR among other GPUs remains unchanged
            if gpu_num == 1:
                other_max = 0.0
            else:
                other_max = max(cur_kvprs[:gpu_id] + cur_kvprs[gpu_id+1:])
            new_max = max(other_max, pred_k)
            if (new_max < best_new_max) or (abs(new_max - best_new_max) < 1e-12 and (pred_k < best_pred_kvpr or (abs(pred_k - best_pred_kvpr) < 1e-12 and rem > best_rem))):
                best_new_max = new_max
                best_pred_kvpr = pred_k
                best_rem = rem
                best_gpu = gpu_id

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {model.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {shared_kv}"
            )

        placement[best_gpu].append(model)
        shared_kv[best_gpu] -= size
        weighted_req_rate[best_gpu] += w
        cur_kvprs[best_gpu] = kvpr(weighted_req_rate[best_gpu], shared_kv[best_gpu])

    # 2) Local search to reduce max KVPR via moves and swaps
    def current_kvprs():
        return [kvpr(weighted_req_rate[i], shared_kv[i]) for i in range(gpu_num)]

    def recalc_kvprs_with_changes(changes):
        # changes: dict {gpu_id: (new_weight, new_mem)}
        kvprs = []
        for i in range(gpu_num):
            if i in changes:
                w, mem = changes[i]
                kvprs.append(kvpr(w, mem))
            else:
                kvprs.append(kvpr(weighted_req_rate[i], shared_kv[i]))
        return kvprs

    max_iterations = max(1, len(models) * 5)
    eps = 1e-12

    for _ in range(max_iterations):
        kvprs = current_kvprs()
        baseline_max = max(kvprs)
        if baseline_max == float('inf') and all(mem == 0 for mem in shared_kv):
            # All GPUs are full; no feasible move exists to reduce infinite KVPR
            break

        hot_gpu = max(range(gpu_num), key=lambda i: kvprs[i])

        best_improvement = 0.0
        best_action = None  # ("move", model, tgt) or ("swap", model_a, src, model_b, tgt)

        # Try single-model moves from hot_gpu
        for model in placement[hot_gpu]:
            size_a = model.model_size
            w_a = model_weight(model)
            for tgt in range(gpu_num):
                if tgt == hot_gpu:
                    continue
                if shared_kv[tgt] - size_a < 0:
                    continue
                # Evaluate new KVPR after move
                new_hot_mem = shared_kv[hot_gpu] + size_a
                new_hot_w = weighted_req_rate[hot_gpu] - w_a
                new_tgt_mem = shared_kv[tgt] - size_a
                new_tgt_w = weighted_req_rate[tgt] + w_a
                kvprs_new = recalc_kvprs_with_changes({
                    hot_gpu: (new_hot_w, new_hot_mem),
                    tgt: (new_tgt_w, new_tgt_mem),
                })
                new_max = max(kvprs_new)
                improvement = baseline_max - new_max
                if improvement > best_improvement + eps:
                    best_improvement = improvement
                    best_action = ("move", model, hot_gpu, tgt)

        # If no beneficial move, try pairwise swaps between hot_gpu and others
        if best_action is None:
            for tgt in range(gpu_num):
                if tgt == hot_gpu or not placement[tgt]:
                    continue
                for model_a in placement[hot_gpu]:
                    size_a = model_a.model_size
                    w_a = model_weight(model_a)
                    for model_b in placement[tgt]:
                        size_b = model_b.model_size
                        w_b = model_weight(model_b)
                        new_hot_mem = shared_kv[hot_gpu] + size_a - size_b
                        new_tgt_mem = shared_kv[tgt] + size_b - size_a
                        if new_hot_mem < 0 or new_tgt_mem < 0:
                            continue
                        new_hot_w = weighted_req_rate[hot_gpu] - w_a + w_b
                        new_tgt_w = weighted_req_rate[tgt] - w_b + w_a
                        kvprs_new = recalc_kvprs_with_changes({
                            hot_gpu: (new_hot_w, new_hot_mem),
                            tgt: (new_tgt_w, new_tgt_mem),
                        })
                        new_max = max(kvprs_new)
                        improvement = baseline_max - new_max
                        if improvement > best_improvement + eps:
                            best_improvement = improvement
                            best_action = ("swap", model_a, hot_gpu, model_b, tgt)

        if best_action is None:
            break  # no more improvements

        # Apply the best action found
        if best_action[0] == "move":
            _, model, src, tgt = best_action
            # Update placement
            placement[src].remove(model)
            placement[tgt].append(model)
            # Update memory and weights
            w = model_weight(model)
            size = model.model_size
            shared_kv[src] += size
            weighted_req_rate[src] -= w
            shared_kv[tgt] -= size
            weighted_req_rate[tgt] += w
        else:
            _, model_a, src, model_b, tgt = best_action
            # Swap between src (hot) and tgt
            placement[src].remove(model_a)
            placement[tgt].remove(model_b)
            placement[src].append(model_b)
            placement[tgt].append(model_a)
            w_a = model_weight(model_a)
            w_b = model_weight(model_b)
            s_a = model_a.model_size
            s_b = model_b.model_size
            shared_kv[src] += s_a - s_b
            shared_kv[tgt] += s_b - s_a
            weighted_req_rate[src] += -w_a + w_b
            weighted_req_rate[tgt] += -w_b + w_a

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