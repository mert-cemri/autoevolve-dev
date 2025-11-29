GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

# New replacement code
def compute_model_placement(gpu_num, models):
    """
    Hybrid exact + greedy (Type C):
    - Select K largest models (K=min(4,len(models))) as a block.
    - Enumerate all feasible assignments of the block via DFS with pruning:
        * prune if memory infeasible
        * prune if partial max-KVPR >= best complete placement
    - For each complete block assignment, greedily place remaining models to
      minimize the global max KVPR.
    - Return the best complete placement; apply a light local search to polish.
    """
    M = GPU_MEM_SIZE
    EPS = 1e-9

    if gpu_num <= 0:
        return {}

    # Helpers
    def kvpr_val(l, r):
        return l / r if r > 0 else (float("inf") if l > 0 else 0.0)

    def global_max_kvpr(load, mem):
        mx = 0.0
        for i in range(gpu_num):
            v = kvpr_val(load[i], mem[i])
            if v > mx:
                mx = v
        return mx

    def greedy_complete(init_place, init_mem, init_load, rem_models):
        place = {i: list(init_place[i]) for i in range(gpu_num)}
        mem = init_mem[:]
        load = init_load[:]

        # prioritize by standalone impact
        order = sorted(
            rem_models,
            key=lambda m: (m.req_rate / m.slo) / max(M - m.model_size, EPS),
            reverse=True,
        )

        for m in order:
            a = m.req_rate / m.slo
            s = m.model_size
            cur = [kvpr_val(load[i], mem[i]) for i in range(gpu_num)]
            best = None
            best_val = float("inf")
            for i in range(gpu_num):
                if s <= mem[i] and mem[i] > 0:
                    den = mem[i] - s
                    new_k = kvpr_val(load[i] + a, den)
                    mo = 0.0
                    if gpu_num > 1:
                        for j in range(gpu_num):
                            if j != i and cur[j] > mo:
                                mo = cur[j]
                    cand = new_k if new_k > mo else mo
                    if cand < best_val:
                        best_val = cand
                        best = i
            if best is None:
                # No feasible completion
                return None, float("inf")
            place[best].append(m)
            load[best] += a
            mem[best] -= s

        return place, global_max_kvpr(load, mem)

    # Baseline: greedy placement for all models to get an initial bound
    empty_place = {i: [] for i in range(gpu_num)}
    base_place, base_val = greedy_complete(
        empty_place,
        [M] * gpu_num,
        [0.0] * gpu_num,
        list(models),
    )
    if base_place is None:  # Should not occur under feasible tests
        raise ValueError("Unable to place all models greedily.")

    best_place = base_place
    best_val = base_val

    # Select K largest models as the exact block
    K = min(4, len(models))
    by_size = sorted(models, key=lambda m: m.model_size, reverse=True)
    block = by_size[:K]
    block_ids = set(map(id, block))
    remaining = [m for m in models if id(m) not in block_ids]

    # Enumerate feasible assignments for the block with pruning
    place = {i: [] for i in range(gpu_num)}
    mem = [M] * gpu_num
    load = [0.0] * gpu_num

    # Precompute weight and size for block models for speed
    b_weight = [m.req_rate / m.slo for m in block]
    b_size = [m.model_size for m in block]

    def dfs(idx):
        nonlocal best_place, best_val
        # Prune by current lower bound on KVPR
        partial_lb = global_max_kvpr(load, mem)
        if partial_lb >= best_val - 1e-12:
            return

        if idx == K:
            # Complete the remaining models greedily
            completed_place, val = greedy_complete(place, mem, load, remaining)
            if completed_place is not None and val + 1e-12 < best_val:
                best_val = val
                best_place = completed_place
            return

        # Try assigning current block model to feasible GPUs
        a = b_weight[idx]
        s = b_size[idx]

        # Order GPUs by (low kvpr, high remaining mem) to find good branches early
        gpu_order = list(range(gpu_num))
        gpu_order.sort(key=lambda g: (kvpr_val(load[g], mem[g]), -mem[g]))

        for g in gpu_order:
            if s <= mem[g]:
                # assign
                place[g].append(block[idx])
                load[g] += a
                mem[g] -= s

                dfs(idx + 1)

                # backtrack
                mem[g] += s
                load[g] -= a
                place[g].pop()

    # Run DFS; if no feasible (unlikely), fall back to baseline
    dfs(0)

    # Light local search on the best placement to polish
    # Recompute load/mem from best_place
    mem = [M] * gpu_num
    load = [0.0] * gpu_num
    for g in range(gpu_num):
        for m in best_place[g]:
            mem[g] -= m.model_size
            load[g] += m.req_rate / m.slo

    base_max = global_max_kvpr(load, mem)

    def try_improve_move_swap(max_iters=25):
        nonlocal best_place, load, mem, base_max
        for _ in range(max_iters):
            improved = False
            # Single moves
            for g1 in range(gpu_num):
                if improved:
                    break
                for idx_m, m in enumerate(list(best_place[g1])):
                    a1 = m.req_rate / m.slo
                    s1 = m.model_size
                    for g2 in range(gpu_num):
                        if g2 == g1 or s1 > mem[g2]:
                            continue
                        l1 = load[g1] - a1
                        r1 = mem[g1] + s1
                        l2 = load[g2] + a1
                        r2 = mem[g2] - s1
                        new_max = 0.0
                        for k in range(gpu_num):
                            if k == g1:
                                v = kvpr_val(l1, r1)
                            elif k == g2:
                                v = kvpr_val(l2, r2)
                            else:
                                v = kvpr_val(load[k], mem[k])
                            if v > new_max:
                                new_max = v
                        if new_max + 1e-12 < base_max:
                            best_place[g1].pop(idx_m)
                            best_place[g2].append(m)
                            load[g1], mem[g1] = l1, r1
                            load[g2], mem[g2] = l2, r2
                            base_max = new_max
                            improved = True
                            break
                if improved:
                    break
            if improved:
                continue
            # Pairwise swaps
            for g1 in range(gpu_num):
                if improved:
                    break
                for i_idx, m in enumerate(best_place[g1]):
                    a1 = m.req_rate / m.slo
                    s1 = m.model_size
                    for g2 in range(gpu_num):
                        if g2 == g1:
                            continue
                        for j_idx, n in enumerate(best_place[g2]):
                            a2 = n.req_rate / n.slo
                            s2 = n.model_size
                            r1 = mem[g1] + s1 - s2
                            r2 = mem[g2] + s2 - s1
                            if r1 < 0 or r2 < 0:
                                continue
                            l1 = load[g1] - a1 + a2
                            l2 = load[g2] - a2 + a1
                            new_max = 0.0
                            for k in range(gpu_num):
                                if k == g1:
                                    v = kvpr_val(l1, r1)
                                elif k == g2:
                                    v = kvpr_val(l2, r2)
                                else:
                                    v = kvpr_val(load[k], mem[k])
                                if v > new_max:
                                    new_max = v
                            if new_max + 1e-12 < base_max:
                                best_place[g1][i_idx], best_place[g2][j_idx] = best_place[g2][j_idx], best_place[g1][i_idx]
                                load[g1], mem[g1] = l1, r1
                                load[g2], mem[g2] = l2, r2
                                base_max = new_max
                                improved = True
                                break
                        if improved:
                            break
                if improved:
                    break
            if not improved:
                break

    try_improve_move_swap(max_iters=25)

    return best_place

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
