GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Minimize the maximum KVPR via binary search on target K with a branch-and-bound
    feasibility checker using backtracking and functools.lru_cache over canonicalized
    GPU states. Constraints per GPU under target K:
      sum(a_i) + K * sum(b_i) <= K * M, and sum(b_i) < M
    where a_i = req_rate/slo and b_i = model_size, M = GPU_MEM_SIZE.
    """
    from functools import lru_cache

    M = GPU_MEM_SIZE

    # Trivial cases
    if gpu_num <= 0:
        return {}
    if not models:
        return {i: [] for i in range(gpu_num)}

    # Each model must leave strictly positive remaining memory on its GPU
    for m in models:
        if m.model_size >= M:
            raise ValueError("Unable to place models within memory constraints.")

    n = len(models)
    a = [m.req_rate / m.slo for m in models]
    b = [m.model_size for m in models]

    # Quick global memory infeasibility: equality is impossible due to strict positivity
    total_b = sum(b)
    if total_b == gpu_num * M:
        raise ValueError("Unable to place models within memory constraints.")

    def feasible(K, want_assignment=False, node_budget=200000):
        cap_w = K * M
        w = [a[i] + K * b[i] for i in range(n)]

        # Per-item feasibility
        for i in range(n):
            if w[i] > cap_w or b[i] >= M:
                return (False, None) if want_assignment else False

        # Order items by decreasing weight a_i + K*b_i (tie-break by size)
        order = sorted(range(n), key=lambda i: (w[i], b[i]), reverse=True)
        w_ord = [w[i] for i in order]
        b_ord = [b[i] for i in order]
        models_ord = [models[i] for i in order]

        # Suffix sums for pruning
        suff_w = [0.0] * (n + 1)
        suff_b = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suff_w[i] = suff_w[i + 1] + w_ord[i]
            suff_b[i] = suff_b[i + 1] + b_ord[i]

        # Quantization scales for stable cache keys
        mem_scale = 10**6
        w_scale = 10**6

        def canon_state(rem_mem, rem_w):
            # Sort pairs to remove GPU label symmetry; use ints for cache stability
            pairs = sorted((int(round(m * mem_scale)), int(round(x * w_scale))) for m, x in zip(rem_mem, rem_w))
            return tuple(pairs)

        visited = [0]  # node counter to avoid worst-case blowup

        @lru_cache(maxsize=None)
        def dfs_cached(i, state):
            visited[0] += 1
            if visited[0] > node_budget:
                return False

            # Prune by total remaining weighted-capacity and memory
            total_rem_w = sum(x for _, x in state) / w_scale
            total_rem_m = sum(m for m, _ in state) / mem_scale
            if suff_w[i] > total_rem_w:
                return False
            if suff_b[i] >= total_rem_m:
                return False

            if i == n:
                return True

            wi = w_ord[i]
            bi = b_ord[i]

            # Expand state into lists for candidate selection
            lst = list(state)
            rem = [m / mem_scale for (m, _) in lst]
            remw = [x / w_scale for (_, x) in lst]

            # Candidate GPUs: those that can accommodate both constraints
            candidates = []
            for j in range(len(lst)):
                if bi < rem[j] and wi <= remw[j]:
                    candidates.append((remw[j] - wi, rem[j] - bi, j))
            # Symmetry breaking: avoid trying identical bin shapes multiple times
            seen_shapes = set()
            candidates.sort()
            for _, _, j in candidates:
                shape_key = (int(round(rem[j] * mem_scale)), int(round(remw[j] * w_scale)))
                if shape_key in seen_shapes:
                    continue
                seen_shapes.add(shape_key)
                # Place item i into bin j
                rem_new = rem[:]
                remw_new = remw[:]
                rem_new[j] -= bi
                remw_new[j] -= wi
                new_state = canon_state(rem_new, remw_new)
                if dfs_cached(i + 1, new_state):
                    return True
            return False

        # Initial canonical state: all GPUs identical
        init_state = canon_state([M] * gpu_num, [cap_w] * gpu_num)
        feas = dfs_cached(0, init_state)
        if not feas:
            return (False, None) if want_assignment else False
        if not want_assignment:
            return True

        # Reconstruct an explicit assignment (no cache for simplicity, but with pruning)
        rem_mem = [M] * gpu_num
        rem_w = [cap_w] * gpu_num
        assign_bins = [None] * n

        def dfs_assign(i):
            if i == n:
                return True
            # Prune by remaining sums (necessary conditions)
            if suff_w[i] > sum(rem_w):
                return False
            if suff_b[i] >= sum(rem_mem):
                return False

            wi = w_ord[i]
            bi = b_ord[i]
            candidates = []
            for g in range(gpu_num):
                if bi < rem_mem[g] and wi <= rem_w[g]:
                    candidates.append((rem_w[g] - wi, rem_mem[g] - bi, -rem_mem[g], g))
            candidates.sort()

            shape_seen = set()
            for _, _, _, g in candidates:
                shape_key = (int(round(rem_mem[g] * mem_scale)), int(round(rem_w[g] * w_scale)))
                if shape_key in shape_seen:
                    continue
                shape_seen.add(shape_key)
                rem_mem[g] -= bi
                rem_w[g] -= wi
                if dfs_assign(i + 1):
                    assign_bins[i] = g
                    return True
                rem_mem[g] += bi
                rem_w[g] += wi
            return False

        ok_assign = dfs_assign(0)
        if not ok_assign:
            # Should not happen since feasibility succeeded; fall back to feasibility True without placement
            return True, None

        placement = {i: [] for i in range(gpu_num)}
        for idx_in_order, bin_idx in enumerate(assign_bins):
            placement[bin_idx].append(models_ord[idx_in_order])
        return True, placement

    # Exponential search to find an initial feasible upper bound on K
    K = 1e-9
    hi_assignment = None
    for _ in range(50):
        ok, pl = feasible(K, want_assignment=True)
        if ok:
            hi = K
            hi_assignment = pl
            break
        K *= 2.0
    else:
        # Fallback: memory-only best-fit decreasing if search fails to find any feasible K
        placement = {i: [] for i in range(gpu_num)}
        rem = [M] * gpu_num
        for m in sorted(models, key=lambda x: x.model_size, reverse=True):
            idx, best_res = -1, float('inf')
            for g in range(gpu_num):
                if m.model_size <= rem[g]:
                    res = rem[g] - m.model_size
                    if res < best_res:
                        best_res, idx = res, g
            if idx == -1:
                raise ValueError("Unable to place models within memory constraints.")
            placement[idx].append(m)
            rem[idx] -= m.model_size
        return placement

    # Binary search to minimize K; keep the latest feasible placement
    lo, hi = 0.0, hi
    best_pl = hi_assignment
    for _ in range(28):
        mid = (lo + hi) / 2.0
        ok, pl = feasible(mid, want_assignment=True)
        if ok:
            hi = mid
            if pl is not None:
                best_pl = pl
        else:
            lo = mid

    return best_pl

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
