GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Minimize the maximum KVPR across GPUs subject to memory constraints.
    Combines a strong greedy baseline with a bin-search feasibility check
    using the transformation w_T = a + T*s and a light local refinement.
    """
    if gpu_num <= 0:
        return {}

    # Basic feasibility: every model must fit on a single GPU
    for m in models:
        if m.model_size > GPU_MEM_SIZE:
            raise ValueError(f"Model size {m.model_size} exceeds single-GPU memory {GPU_MEM_SIZE}GB")

    def safe_div(x, y):
        return x / y if y != 0 else float('inf')

    # Evaluate max KVPR for a placement
    def calc_RM(place):
        R = [0.0] * gpu_num
        M = [GPU_MEM_SIZE] * gpu_num
        for i in range(gpu_num):
            for mdl in place[i]:
                R[i] += safe_div(mdl.req_rate, mdl.slo)
                M[i] -= mdl.model_size
        return R, M

    def eval_max(R, M):
        mx = 0.0
        for r, m in zip(R, M):
            if m <= 0:
                return float('inf')
            v = r / m
            if v > mx:
                mx = v
        return mx

    # Greedy min-max assignment used to produce a strong upper bound
    def greedy_order(order, avoid_zero=True):
        placement = {i: [] for i in range(gpu_num)}
        M = [GPU_MEM_SIZE] * gpu_num
        R = [0.0] * gpu_num
        for model in order:
            a = safe_div(model.req_rate, model.slo)
            s = model.model_size
            best_i, best_max, best_mem, best_self = None, float('inf'), -1.0, float('inf')
            for i in range(gpu_num):
                if s <= M[i] and ((M[i] - s) > 0 or not avoid_zero):
                    newM = M[i] - s
                    newR = R[i] + a
                    maxv = 0.0
                    for j in range(gpu_num):
                        denom = newM if j == i else M[j]
                        if denom <= 0:
                            maxv = float('inf'); break
                        numer = newR if j == i else R[j]
                        v = numer / denom
                        if v > maxv:
                            maxv = v
                    selfv = float('inf') if newM <= 0 else (newR / newM)
                    if (maxv < best_max or
                        (maxv == best_max and (selfv < best_self or (selfv == best_self and newM > best_mem)))):
                        best_i, best_max, best_mem, best_self = i, maxv, newM, selfv
            if best_i is None:
                return None
            placement[best_i].append(model)
            R[best_i] += a
            M[best_i] -= s
        return placement

    # Build diverse orderings for the greedy baseline
    ms = list(models)
    orders = [
        sorted(ms, key=lambda m: safe_div(m.req_rate, m.slo), reverse=True),
        sorted(ms, key=lambda m: safe_div(safe_div(m.req_rate, m.slo), max(m.model_size, 1e-9)), reverse=True),
        sorted(ms, key=lambda m: m.model_size, reverse=True),
        sorted(ms, key=lambda m: m.model_size),
    ]

    best_place, best_score = None, float('inf')
    for order in orders:
        pl = greedy_order(order, avoid_zero=True)
        if pl is None:
            continue
        R, M = calc_RM(pl)
        sc = eval_max(R, M)
        if sc < best_score:
            best_score, best_place = sc, pl

    # If still nothing (extremely rare), allow exact-fill as a last resort
    if best_place is None:
        for order in orders:
            pl = greedy_order(order, avoid_zero=False)
            if pl is None:
                continue
            R, M = calc_RM(pl)
            sc = eval_max(R, M)
            if sc < best_score:
                best_score, best_place = sc, pl
        if best_place is None:
            raise ValueError("Unable to place all models within GPU memory.")
    ub = best_score if best_score > 0 else 1.0

    # Lower bound on optimal max KVPR: place each model alone on a GPU
    lb = 0.0
    for m in models:
        if m.model_size < GPU_MEM_SIZE:
            lb = max(lb, safe_div(m.req_rate, m.slo) / (GPU_MEM_SIZE - m.model_size))
        else:
            lb = float('inf')

    # Bin-search using transformed weights w_T = a + T*s with capacity T*GPU_MEM_SIZE
    def pack_with_T(T):
        cap = T * GPU_MEM_SIZE
        weights = []
        for m in models:
            a = safe_div(m.req_rate, m.slo)
            w = a + T * m.model_size
            if w > cap + 1e-12 or m.model_size > GPU_MEM_SIZE + 1e-12:
                return None
            weights.append((w, m))
        # Best-Fit-Decreasing on w_T (ties broken by larger model size)
        result = {i: [] for i in range(gpu_num)}
        used_w = [0.0] * gpu_num
        used_mem = [0.0] * gpu_num
        for w, m in sorted(weights, key=lambda t: (t[0], t[1].model_size), reverse=True):
            best_idx, best_slack = None, float('inf')
            for i in range(gpu_num):
                if used_w[i] + w <= cap + 1e-9 and used_mem[i] + m.model_size <= GPU_MEM_SIZE + 1e-9:
                    slack = cap - (used_w[i] + w)
                    if slack < best_slack:
                        best_slack, best_idx = slack, i
            if best_idx is None:
                return None
            result[best_idx].append(m)
            used_w[best_idx] += w
            used_mem[best_idx] += m.model_size
        return result

    if not (lb < ub and lb != float('inf')):
        final = best_place
    else:
        lo, hi = lb, ub
        final = best_place
        for _ in range(20):  # sufficient precision for our purposes
            mid = (lo + hi) / 2.0
            pl = pack_with_T(mid)
            if pl is not None:
                final = pl
                hi = mid
            else:
                lo = mid

    # Light local refinement: move one model off the worst GPU if it helps
    def refine(place, steps=2):
        R, M = calc_RM(place)
        base = eval_max(R, M)
        for _ in range(steps):
            kv = [float('inf') if m <= 0 else (r / m) for r, m in zip(R, M)]
            worst = max(range(gpu_num), key=lambda i: kv[i])
            improved = False
            for mdl in list(place[worst]):
                a = safe_div(mdl.req_rate, mdl.slo)
                s = mdl.model_size
                for tgt in range(gpu_num):
                    if tgt == worst or s > M[tgt]:
                        continue
                    Rw, Mw = R[worst] - a, M[worst] + s
                    Rt, Mt = R[tgt] + a, M[tgt] - s
                    if Mt <= 0:
                        continue
                    mx = 0.0
                    for i in range(gpu_num):
                        rr, mm = (Rw, Mw) if i == worst else ((Rt, Mt) if i == tgt else (R[i], M[i]))
                        if mm <= 0:
                            mx = float('inf'); break
                        v = rr / mm
                        if v > mx:
                            mx = v
                    if mx + 1e-12 < base:
                        place[worst].remove(mdl)
                        place[tgt].append(mdl)
                        R[worst], M[worst] = Rw, Mw
                        R[tgt], M[tgt] = Rt, Mt
                        base = mx
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return place

    return refine(final)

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
