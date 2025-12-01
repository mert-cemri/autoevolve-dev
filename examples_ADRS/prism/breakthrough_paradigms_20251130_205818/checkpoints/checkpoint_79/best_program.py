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
    # Precompute loads (w = req_rate/slo) and sizes, and quick feasibility checks
    models = list(models)
    items = []
    total_size = 0.0
    total_w = 0.0
    for m in models:
        if m.model_size > GPU_MEM_SIZE:
            raise ValueError(f"Model of size {m.model_size} GB exceeds single-GPU memory {GPU_MEM_SIZE} GB")
        w = m.req_rate / m.slo
        s = m.model_size
        items.append((m, w, s))
        total_size += s
        total_w += w
    if total_size > gpu_num * GPU_MEM_SIZE:
        raise ValueError("Total model sizes exceed total GPU memory")

    EPS = 1e-12
    MEM_SCALE = 1000      # scale memory to milligigabytes
    W_SCALE = 1000000     # scale w to micro-units to keep integer states

    from functools import lru_cache
    from collections import defaultdict, deque

    def order_items(T):
        # Deterministic stable order by "demand" key
        return sorted(items, key=lambda x: (x[1] + T * x[2], x[2], x[1]), reverse=True)

    def feasible(T, want_assignment=False):
        ordered = order_items(T)
        n = len(ordered)
        w_list = [w for (_, w, _) in ordered]
        s_list = [s for (_, _, s) in ordered]

        # Suffix sums for pruning
        suf_w = [0.0] * (n + 1)
        suf_s = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suf_w[i] = suf_w[i + 1] + w_list[i]
            suf_s[i] = suf_s[i + 1] + s_list[i]

        # Per-item necessary bound
        for w, s in zip(w_list, s_list):
            denom = GPU_MEM_SIZE - s
            if denom <= EPS and w > EPS:
                return (False, None)
            if denom > EPS and w / denom > T + 1e-12:
                return (False, None)

        # Initial integer state
        F0 = tuple([int(round(GPU_MEM_SIZE * MEM_SCALE))] * gpu_num)
        W0 = tuple([0] * gpu_num)

        def key_from(F_int, W_int):
            return tuple(sorted(zip(F_int, W_int), reverse=True))

        # For reconstruction of assignment path
        choice = {}

        @lru_cache(maxsize=None)
        def dfs(idx, state_key, sumW_int, sumF_int):
            # Convert state_key back to arrays
            F_int = [p[0] for p in state_key]
            W_int = [p[1] for p in state_key]
            g = len(F_int)

            # Prune by memory capacity
            rem_s = suf_s[idx]
            rem_w = suf_w[idx]
            sumF = sumF_int / MEM_SCALE
            sumW = sumW_int / W_SCALE
            if rem_s - sumF > 1e-9:
                return False
            # Global lower bound on T
            free_after = sumF - rem_s
            if free_after <= EPS:
                if sumW + rem_w > EPS:
                    return False
            else:
                if (sumW + rem_w) > T * free_after + 1e-12:
                    return False

            if idx == n:
                return True

            w = w_list[idx]
            s = s_list[idx]
            w_int = int(round(w * W_SCALE))
            s_int = int(round(s * MEM_SCALE))

            # Quick fit check
            if s_int > max(F_int):
                return False

            tried = set()
            for j in range(g):
                state_pair = (F_int[j], W_int[j])
                if state_pair in tried:
                    continue
                tried.add(state_pair)

                if s_int <= F_int[j]:
                    F_after = (F_int[j] - s_int) / MEM_SCALE
                    W_after = (W_int[j] + w_int) / W_SCALE
                    # Slack check: T*(F_after) - (W_after) >= 0
                    if T * F_after - W_after < -1e-12:
                        continue

                    new_F_int = list(F_int)
                    new_W_int = list(W_int)
                    new_F_int[j] -= s_int
                    new_W_int[j] += w_int
                    new_state_key = tuple(sorted(zip(new_F_int, new_W_int), reverse=True))
                    new_sumW_int = sumW_int + w_int
                    new_sumF_int = sumF_int - s_int

                    if dfs(idx + 1, new_state_key, new_sumW_int, new_sumF_int):
                        choice[(idx, state_key, sumW_int, sumF_int)] = state_pair
                        return True
            return False

        init_key = key_from(F0, W0)
        sumW_int0 = 0
        sumF_int0 = sum(F0)
        ok = dfs(0, init_key, sumW_int0, sumF_int0)
        if not ok:
            return (False, None)
        if not want_assignment:
            return (True, None)

        # Reconstruct a concrete placement mapping back to real GPU indices
        assign = [None] * n
        F_int_actual = [int(round(GPU_MEM_SIZE * MEM_SCALE)) for _ in range(gpu_num)]
        W_int_actual = [0 for _ in range(gpu_num)]

        def build_bins(F_arr, W_arr):
            bins = defaultdict(deque)
            order = sorted(range(gpu_num), key=lambda i: (F_arr[i], W_arr[i]), reverse=True)
            for i in order:
                bins[(F_arr[i], W_arr[i])].append(i)
            return bins

        bins = build_bins(F_int_actual, W_int_actual)
        idx = 0
        state_key = init_key
        sumW_int = sumW_int0
        sumF_int = sumF_int0
        while idx < n:
            pair_used = choice[(idx, state_key, sumW_int, sumF_int)]
            if pair_used not in bins or not bins[pair_used]:
                bins = build_bins(F_int_actual, W_int_actual)
            j_idx = bins[pair_used].popleft()
            assign[idx] = j_idx

            s_int = int(round(s_list[idx] * MEM_SCALE))
            w_int = int(round(w_list[idx] * W_SCALE))
            F_int_actual[j_idx] -= s_int
            W_int_actual[j_idx] += w_int

            bins = build_bins(F_int_actual, W_int_actual)
            state_key = key_from(F_int_actual, W_int_actual)
            sumW_int += w_int
            sumF_int -= s_int
            idx += 1

        placement = {i: [] for i in range(gpu_num)}
        for pos, g in enumerate(assign):
            placement[g].append(ordered[pos][0])
        return (True, placement)

    # Binary search bounds for T
    total_free = gpu_num * GPU_MEM_SIZE - total_size
    L_global = (total_w / max(total_free, EPS)) if items else 0.0
    L_items = 0.0
    for _, w, s in items:
        denom = GPU_MEM_SIZE - s
        if denom <= EPS and w > EPS:
            L_items = float('inf')
            break
        if denom > EPS:
            L_items = max(L_items, w / denom)
    L = max(0.0, L_global, L_items)

    U = max(1.0, L if L > 0 else 1.0)
    ok, plU = feasible(U, want_assignment=True)
    while not ok and U < 1e12:
        U *= 2.0
        ok, plU = feasible(U, want_assignment=True)
    if not ok:
        # Fallback: memory-only placement to ensure a valid mapping if DFS fails at extreme Ts
        F = [GPU_MEM_SIZE] * gpu_num
        placement = {i: [] for i in range(gpu_num)}
        for m, w, s in sorted(items, key=lambda x: x[2], reverse=True):
            best = None
            best_free = -1.0
            for i in range(gpu_num):
                if s <= F[i] and F[i] > best_free:
                    best, best_free = i, F[i]
            if best is None:
                raise ValueError("Unable to place models within GPU memory constraints")
            placement[best].append(m)
            F[best] -= s
        return placement

    best_pl = plU
    low, high = L, U
    for _ in range(40):
        mid = (low + high) / 2.0
        ok, pl = feasible(mid, want_assignment=True)
        if ok:
            best_pl = pl
            high = mid
        else:
            low = mid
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
