GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    # Minimize max KVPR via binary search on target T.
    # Breakthrough: exact integer feasibility per T using scipy.optimize.milp when available,
    # with bisection on T. Fallback to greedy feasibility and memory-only packing.
    if gpu_num <= 0:
        return {}
    M = float(GPU_MEM_SIZE)
    total_size = sum(m.model_size for m in models)
    if total_size > gpu_num * M:
        raise ValueError("Total model size exceeds aggregate GPU memory")
    for m in models:
        if m.model_size > M:
            raise ValueError("Model size exceeds single GPU memory")

    n = len(models)
    if n == 0:
        return {i: [] for i in range(gpu_num)}

    # Numeric arrays
    try:
        import numpy as np
    except Exception:
        # numpy may not be strictly required, but evaluator provides it typically
        # If unavailable, fall back to trivial memory-only BFD
        R = [M] * gpu_num
        P = {i: [] for i in range(gpu_num)}
        for mo in sorted(models, key=lambda x: x.model_size, reverse=True):
            j = None
            best = float('inf')
            for g in range(gpu_num):
                if mo.model_size <= R[g]:
                    rem = R[g] - mo.model_size
                    if rem < best:
                        best = rem
                        j = g
            if j is None:
                raise ValueError("Unable to place model by memory")
            P[j].append(mo); R[j] -= mo.model_size
        return P

    s_arr = np.array([float(m.model_size) for m in models], dtype=float)
    w_arr = np.array([float(m.req_rate) / float(m.slo) for m in models], dtype=float)
    eps = 1e-12

    # Greedy feasibility (fallback and for large instances)
    def greedy_try(T):
        R = [M] * gpu_num
        S = [T * M] * gpu_num
        P = {i: [] for i in range(gpu_num)}
        items = sorted(models, key=lambda m: (m.req_rate / m.slo) + T * m.model_size, reverse=True)
        for mo in items:
            s = mo.model_size
            w = mo.req_rate / mo.slo
            c = w + T * s
            best = None
            best_res = float('inf')
            for i in range(gpu_num):
                if s <= R[i] and c <= S[i] + 1e-12:
                    res = S[i] - c
                    if res < best_res:
                        best_res = res
                        best = i
            if best is None:
                return None
            P[best].append(mo)
            R[best] -= s
            S[best] -= c
        return P

    # Lower bound on T: global and per-model
    free_tot = gpu_num * M - float(np.sum(s_arr))
    total_w = float(np.sum(w_arr))
    lb_global = (total_w / max(free_tot, eps)) if n > 0 else 0.0
    # per-model bound; if s == M and w > 0, bound is inf -> will make MILP infeasible, but greedy can still place
    lb_items = []
    for si, wi in zip(s_arr, w_arr):
        if si >= M - 1e-15:
            lb_items.append(float('inf') if wi > 0 else 0.0)
        else:
            lb_items.append(wi / max(M - si, eps))
    lb_item = float(np.max(lb_items)) if lb_items else 0.0
    lo_bound = max(0.0, lb_global, lb_item if np.isfinite(lb_item) else 0.0)

    # MILP feasibility check using scipy.optimize.milp if available and problem is small enough
    use_milp = False
    def milp_bisect_and_solve():
        # returns placement dict or None
        try:
            from scipy.optimize import milp, Bounds, LinearConstraint
        except Exception:
            return None

        # Limit MILP to modest instances to keep runtime bounded
        G = int(gpu_num)
        N = int(n)
        max_vars = 400  # cap variables to keep quick
        if N * G > max_vars:
            return None

        var_count = N * G

        # Prebuild constant parts of constraint matrices
        # Equality: for each model i, sum_g x_{i,g} = 1
        Aeq = np.zeros((N, var_count), dtype=float)
        for i in range(N):
            Aeq[i, i * G:(i + 1) * G] = 1.0
        beq = np.ones(N, dtype=float)

        # Per-GPU memory constraint rows (sum_i s_i x_{i,g} <= M)
        Amem = np.zeros((G, var_count), dtype=float)
        for g in range(G):
            for i in range(N):
                Amem[g, i * G + g] = s_arr[i]

        # Helper to solve feasibility at T and optionally return assignment
        def solve_T(T, need_solution):
            T = float(T)
            # KVPR linearized constraints per GPU: sum_i (w_i + T*s_i) x_{i,g} <= T*M
            Akv = np.zeros((G, var_count), dtype=float)
            coeff = w_arr + T * s_arr
            for g in range(G):
                for i in range(N):
                    Akv[g, i * G + g] = coeff[i]

            constraints = [
                LinearConstraint(Aeq, beq, beq),
                LinearConstraint(Amem, -np.inf * np.ones(G), (M + 1e-9) * np.ones(G)),
                LinearConstraint(Akv, -np.inf * np.ones(G), (T * M + 1e-9) * np.ones(G)),
            ]
            # Binary variables in [0,1]
            c_obj = np.zeros(var_count, dtype=float)  # pure feasibility
            integrality = np.ones(var_count, dtype=int)
            bounds = Bounds(lb=np.zeros(var_count), ub=np.ones(var_count))
            try:
                res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints,
                           options={'time_limit': 0.5})
            except Exception:
                return None
            if not getattr(res, "success", False):
                return None
            if not need_solution:
                return {}  # any non-None indicates feasible
            x = np.array(res.x, dtype=float)
            # Build placement from integer solution (tolerant to tiny numeric noise)
            placement = {g: [] for g in range(G)}
            for i in range(N):
                block = x[i * G:(i + 1) * G]
                g_idx = int(np.argmax(block))
                placement[g_idx].append(models[i])
            return placement

        # Initialize hi via doubling using MILP feasibility
        lo = float(max(lo_bound, 0.0))
        hi = max(lo, 1e-9)
        ans = solve_T(hi, True)
        tries = 0
        while ans is None and hi < 1e12 and tries < 16:
            hi *= 2.0
            ans = solve_T(hi, True)
            tries += 1
        if ans is None:
            return None

        # Bisection using MILP feasibility
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            cand = solve_T(mid, True)
            if cand is not None:
                hi = mid
                ans = cand
            else:
                lo = mid
        return ans

    ans_milp = milp_bisect_and_solve()
    if ans_milp is not None:
        return ans_milp

    # Fallback to greedy feasibility parametric search
    hi = max(1.0, lo_bound if np.isfinite(lo_bound) else 1.0)
    ans = greedy_try(hi)
    tries = 0
    while ans is None and hi < 1e12 and tries < 60:
        hi *= 2.0
        ans = greedy_try(hi)
        tries += 1
    if ans is None:
        # Fallback: memory-only best-fit to guarantee feasibility when possible
        R = [M] * gpu_num
        P = {i: [] for i in range(gpu_num)}
        for mo in sorted(models, key=lambda x: x.model_size, reverse=True):
            idx = max((i for i in range(gpu_num) if mo.model_size <= R[i]), key=lambda i: R[i], default=None)
            if idx is None:
                raise ValueError("Unable to place model by memory")
            P[idx].append(mo)
            R[idx] -= mo.model_size
        return P

    lo = 0.0
    for _ in range(25):
        mid = (lo + hi) / 2.0
        cand = greedy_try(mid)
        if cand is not None:
            hi = mid
            ans = cand
        else:
            lo = mid
    return ans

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
