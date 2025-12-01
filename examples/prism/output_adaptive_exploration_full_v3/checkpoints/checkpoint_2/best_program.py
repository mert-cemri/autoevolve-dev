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

    # Alternative strategy:
    # 1) Produce an initial placement using a best-fit-decreasing-by-size heuristic,
    #    selecting the GPU that minimizes projected KVPR after placing the model.
    # 2) Apply local search with greedy single-move and pairwise-swap improvements
    #    to reduce the maximum KVPR across GPUs.

    if gpu_num <= 0:
        return {}

    # Per-GPU state
    placement = {i: [] for i in range(gpu_num)}
    remaining_mem = [GPU_MEM_SIZE for _ in range(gpu_num)]
    load = [0.0 for _ in range(gpu_num)]  # sum of r_j / s_j per GPU

    EPS = 1e-9

    def model_weight(m):
        return m.req_rate / m.slo

    def projected_kvpr(l, rem):
        # KVPR proxy used for decision making
        return l / max(EPS, rem)

    def current_kvprs():
        return [projected_kvpr(load[i], remaining_mem[i]) for i in range(gpu_num)]

    # Initial placement: Best-Fit-Decreasing by size with KVPR-aware selection
    # Sort primarily by size (desc), then by weight (desc) for stability
    sorted_models = sorted(
        models,
        key=lambda m: (m.model_size, model_weight(m)),
        reverse=True,
    )

    for m in sorted_models:
        best_gpu = None
        best_metric = float('inf')
        best_rem_after = None

        w = model_weight(m)
        sz = m.model_size

        for i in range(gpu_num):
            if sz <= remaining_mem[i]:
                # Evaluate projected KVPR after placement
                l_after = load[i] + w
                rem_after = remaining_mem[i] - sz
                kvpr_after = projected_kvpr(l_after, rem_after)

                # Tie-breaker: prefer tighter fit (smaller remaining memory),
                # then smaller GPU id for determinism
                candidate = (kvpr_after, rem_after, i)
                if (candidate[0] < best_metric or
                    (candidate[0] == best_metric and (best_rem_after is not None and rem_after < best_rem_after)) or
                    (candidate[0] == best_metric and best_rem_after == rem_after and (best_gpu is not None and i < best_gpu))):
                    best_metric = candidate[0]
                    best_gpu = i
                    best_rem_after = rem_after

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {remaining_mem}"
            )

        placement[best_gpu].append(m)
        load[best_gpu] += w
        remaining_mem[best_gpu] -= m.model_size

    # Local search: iterative improvements
    def max_kvpr_and_idx():
        kvs = current_kvprs()
        max_idx = max(range(gpu_num), key=lambda i: kvs[i])
        return kvs[max_idx], max_idx, kvs

    def try_single_move(max_idx, kvs):
        # Try moving a single model off the most pressured GPU to reduce max KVPR
        improved = False
        best_move = None  # (delta_max, from_idx, to_idx, model, new_kvs_subset)
        current_max = max(kvs)

        # Sort models on the worst GPU by impact weight descending
        worst_models = sorted(placement[max_idx], key=lambda m: model_weight(m), reverse=True)

        for m in worst_models:
            w = model_weight(m)
            sz = m.model_size

            for j in range(gpu_num):
                if j == max_idx:
                    continue
                if sz <= remaining_mem[j]:
                    # simulate move
                    new_load_i = load[max_idx] - w
                    new_rem_i = remaining_mem[max_idx] + sz
                    new_load_j = load[j] + w
                    new_rem_j = remaining_mem[j] - sz

                    kv_i = projected_kvpr(new_load_i, new_rem_i)
                    kv_j = projected_kvpr(new_load_j, new_rem_j)

                    # Other GPUs unchanged
                    simulated_max = max(
                        kv_i,
                        kv_j,
                        max(kvs[k] for k in range(gpu_num) if k != max_idx and k != j),
                    )

                    if simulated_max + 1e-12 < current_max:
                        delta = current_max - simulated_max
                        # Prefer the move that gives largest reduction; tie-break lower target KVPR then smaller GPU id
                        key = (delta, -kv_j, -j)
                        if best_move is None or key > best_move[0]:
                            best_move = (key, max_idx, j, m, kv_i, kv_j, simulated_max)

        if best_move is not None:
            _, i, j, m, kv_i, kv_j, _ = best_move
            # apply move
            placement[i].remove(m)
            placement[j].append(m)
            w = model_weight(m)
            sz = m.model_size

            load[i] -= w
            remaining_mem[i] += sz
            load[j] += w
            remaining_mem[j] -= sz
            improved = True

        return improved

    def try_pairwise_swap(max_idx, kvs):
        # Try swapping a model from the worst GPU with another GPU's model
        improved = False
        current_max = max(kvs)
        # Sort worst GPU models by weight descending to try impactful swaps first
        worst_models = sorted(placement[max_idx], key=lambda m: model_weight(m), reverse=True)

        for m_a in worst_models:
            w_a = model_weight(m_a)
            sz_a = m_a.model_size

            for j in range(gpu_num):
                if j == max_idx or not placement[j]:
                    continue

                # Sort candidate GPU models by weight ascending to balance
                for m_b in sorted(placement[j], key=lambda m: model_weight(m)):
                    w_b = model_weight(m_b)
                    sz_b = m_b.model_size

                    # Check memory feasibility after swap
                    rem_i_after = remaining_mem[max_idx] + sz_a - sz_b
                    rem_j_after = remaining_mem[j] + sz_b - sz_a
                    if rem_i_after < 0 or rem_j_after < 0:
                        continue

                    # Simulate swap
                    load_i_after = load[max_idx] - w_a + w_b
                    load_j_after = load[j] - w_b + w_a

                    kv_i = projected_kvpr(load_i_after, rem_i_after)
                    kv_j = projected_kvpr(load_j_after, rem_j_after)

                    simulated_max = max(
                        kv_i,
                        kv_j,
                        max(kvs[k] for k in range(gpu_num) if k != max_idx and k != j),
                    )

                    if simulated_max + 1e-12 < current_max:
                        # Apply swap
                        placement[max_idx].remove(m_a)
                        placement[j].remove(m_b)
                        placement[max_idx].append(m_b)
                        placement[j].append(m_a)

                        load[max_idx] = load_i_after
                        remaining_mem[max_idx] = rem_i_after
                        load[j] = load_j_after
                        remaining_mem[j] = rem_j_after

                        improved = True
                        return improved  # early exit after first improving swap

        return improved

    # Perform iterative improvements with a move/swaps budget
    max_iterations = max(10, len(models) * 2)
    for _ in range(max_iterations):
        _, worst_idx, kvs = max_kvpr_and_idx()

        if try_single_move(worst_idx, kvs):
            continue

        # If no single move helps, try swaps
        if try_pairwise_swap(worst_idx, kvs):
            continue

        # No improvement found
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