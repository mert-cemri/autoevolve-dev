GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

# New replacement code
# New replacement code
def compute_model_placement(gpu_num, models):
    """
    Minimize max-KVPR via binary search on target T with a fast feasibility
    check that reduces each GPU to a single knapsack:
      For GPU with memory M and target T, constraint is
        sum(a_m) / (M - sum(s_m)) <= T  <=>  sum(a_m) + T*sum(s_m) <= T*M
      where a_m=req_rate/slo and s_m=model_size.
    We greedily pack by Best-Fit-Decreasing on weight w_m = a_m + T*s_m.
    A tiny local move from the most loaded GPU polishes the result.
    """
    M = GPU_MEM_SIZE
    if gpu_num <= 0:
        return {}
    placement = {i: [] for i in range(gpu_num)}
    if not models:
        return placement

    def a(m):
        return m.req_rate / m.slo

    def try_pack(T):
        cap = T * M
        bins = [cap] * gpu_num
        out = [[] for _ in range(gpu_num)]
        items = sorted(models, key=lambda m: a(m) + T * m.model_size, reverse=True)
        for m in items:
            w = a(m) + T * m.model_size
            best = -1
            best_res = float("inf")
            for i in range(gpu_num):
                r = bins[i] - w
                if r >= -1e-12 and r < best_res:
                    best_res = r
                    best = i
            if best == -1:
                return None
            bins[best] -= w
            out[best].append(m)
        return out

    # Find a high T that is feasible (doubling)
    hb = 0.0
    for m in models:
        denom = M - m.model_size
        if denom <= 0 and a(m) > 0:
            hb = max(hb, 1e9)
        else:
            hb = max(hb, a(m) / max(denom, 1e-9))
    if hb == 0.0:
        hb = 1.0
    pack = try_pack(hb)
    while pack is None and hb < 1e12:
        hb *= 2.0
        pack = try_pack(hb)

    # If still infeasible, fall back to a simple greedy on true KVPR
    if pack is None:
        mem = [M] * gpu_num
        load = [0.0] * gpu_num
        for m in sorted(models, key=lambda m: (m.model_size, a(m)), reverse=True):
            best_i, best_val = -1, float("inf")
            for i in range(gpu_num):
                if m.model_size <= mem[i]:
                    r = mem[i] - m.model_size
                    v = (load[i] + a(m)) / r if r > 0 else float("inf")
                    worst = v
                    for j in range(gpu_num):
                        if j != i:
                            rj = mem[j]
                            wj = load[j] / rj if rj > 0 else (float("inf") if load[j] > 0 else 0.0)
                            if wj > worst:
                                worst = wj
                    if worst < best_val:
                        best_val, best_i = worst, i
            if best_i == -1:
                best_i = max(range(gpu_num), key=lambda i: mem[i])
            placement[best_i].append(m)
            mem[best_i] -= m.model_size
            load[best_i] += a(m)
        return placement

    # Binary search to refine T
    lb = 0.0
    best_pack = pack
    for _ in range(30):
        mid = (lb + hb) / 2.0
        cand = try_pack(mid)
        if cand is None:
            lb = mid
        else:
            hb = mid
            best_pack = cand

    placement = {i: best_pack[i] for i in range(gpu_num)}

    # Light local move from the worst GPU to reduce global max-KVPR
    mem = [M] * gpu_num
    load = [0.0] * gpu_num
    for i in range(gpu_num):
        for m in placement[i]:
            mem[i] -= m.model_size
            load[i] += a(m)

    def kv(l, r):
        return l / r if r > 0 else (float("inf") if l > 0 else 0.0)

    for _ in range(10):
        kvs = [kv(load[i], mem[i]) for i in range(gpu_num)]
        cur_max = max(kvs)
        g1 = kvs.index(cur_max)
        improved = False
        for idx, m in enumerate(list(placement[g1])):
            am, sm = a(m), m.model_size
            for g2 in range(gpu_num):
                if g2 == g1 or sm > mem[g2]:
                    continue
                new_max = 0.0
                for k in range(gpu_num):
                    if k == g1:
                        v = kv(load[k] - am, mem[k] + sm)
                    elif k == g2:
                        v = kv(load[k] + am, mem[k] - sm)
                    else:
                        v = kvs[k]
                    if v > new_max:
                        new_max = v
                if new_max + 1e-12 < cur_max:
                    placement[g1].pop(idx)
                    placement[g2].append(m)
                    load[g1] -= am
                    mem[g1] += sm
                    load[g2] += am
                    mem[g2] -= sm
                    improved = True
                    break
            if improved:
                break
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
