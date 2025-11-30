GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Place models to minimize the resulting max KVPR while fitting memory.
    Uses greedy initialization followed by discrete local search with single moves
    and pairwise swaps to reduce the global max KVPR.
    """
    M = GPU_MEM_SIZE
    tiny = 1e-9

    # Greedy baseline: prioritize models by standalone impact
    sorted_models = sorted(
        models,
        key=lambda m: (m.req_rate / m.slo) / max(M - m.model_size, tiny),
        reverse=True,
    )
    placement = {i: [] for i in range(gpu_num)}
    mem = [M] * gpu_num                      # remaining memory per GPU
    load = [0.0] * gpu_num                   # sum(req_rate/slo) per GPU

    def kvpr_val(l, r):
        if r <= 0:
            return float("inf") if l > 0 else 0.0
        return l / r

    # Greedy min-max assignment
    for m in sorted_models:
        a = m.req_rate / m.slo
        cur = [kvpr_val(load[i], mem[i]) for i in range(gpu_num)]
        best = None
        best_val = float("inf")
        best_local = float("inf")
        best_den = -1.0
        for i in range(gpu_num):
            if m.model_size <= mem[i] and mem[i] > 0:
                den = mem[i] - m.model_size
                new_k = kvpr_val(load[i] + a, den)
                mo = 0.0
                if gpu_num > 1:
                    for j in range(gpu_num):
                        if j != i and cur[j] > mo:
                            mo = cur[j]
                cand = new_k if new_k > mo else mo
                if (cand < best_val or
                    (cand == best_val and (new_k < best_local or
                                           (new_k == best_local and (den > best_den or (den == best_den and (best is None or i < best))))))):
                    best_val = cand
                    best_local = new_k
                    best_den = den
                    best = i
        if best is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. Remaining per-GPU memory: {mem}"
            )
        placement[best].append(m)
        load[best] += a
        mem[best] -= m.model_size

    # Local search: single moves and pairwise swaps to reduce max KVPR
    def current_kvprs():
        return [kvpr_val(load[i], mem[i]) for i in range(gpu_num)]
    def top_two(vals):
        mx1 = -1.0
        mx2 = -1.0
        for v in vals:
            if v > mx1:
                mx2 = mx1
                mx1 = v
            elif v > mx2:
                mx2 = v
        if mx1 < 0.0:
            mx1 = 0.0
        if mx2 < 0.0:
            mx2 = 0.0
        return mx1, mx2

    max_iters = 50
    for _ in range(max_iters):
        improved = False
        cur_vals = current_kvprs()
        base_max, base_second = top_two(cur_vals)

        # Try single-model moves
        order = sorted(range(gpu_num), key=lambda i: cur_vals[i], reverse=True)
        for g1 in order:
            if improved:
                break
            lst1 = placement[g1]
            for idx, m in enumerate(list(lst1)):  # list() to stabilize during pops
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
                    new_second = 0.0
                    for k in range(gpu_num):
                        if k == g1:
                            v = kvpr_val(l1, r1)
                        elif k == g2:
                            v = kvpr_val(l2, r2)
                        else:
                            v = kvpr_val(load[k], mem[k])
                        if v >= new_max:
                            new_second = new_max
                            new_max = v
                        elif v > new_second:
                            new_second = v
                    if (new_max + 1e-12 < base_max) or (abs(new_max - base_max) <= 1e-12 and new_second + 1e-12 < base_second):
                        lst1.pop(idx)
                        placement[g2].append(m)
                        load[g1], mem[g1] = l1, r1
                        load[g2], mem[g2] = l2, r2
                        improved = True
                        break
                if improved:
                    break
        if improved:
            continue

        # Try pairwise swaps
        for g1 in range(gpu_num):
            if improved:
                break
            for i_idx, m in enumerate(placement[g1]):
                a1 = m.req_rate / m.slo
                s1 = m.model_size
                for g2 in range(gpu_num):
                    if g2 == g1:
                        continue
                    for j_idx, n in enumerate(placement[g2]):
                        a2 = n.req_rate / n.slo
                        s2 = n.model_size
                        r1 = mem[g1] + s1 - s2
                        r2 = mem[g2] + s2 - s1
                        if r1 < 0 or r2 < 0:
                            continue
                        l1 = load[g1] - a1 + a2
                        l2 = load[g2] - a2 + a1
                        new_max = 0.0
                        new_second = 0.0
                        for k in range(gpu_num):
                            if k == g1:
                                v = kvpr_val(l1, r1)
                            elif k == g2:
                                v = kvpr_val(l2, r2)
                            else:
                                v = kvpr_val(load[k], mem[k])
                            if v >= new_max:
                                new_second = new_max
                                new_max = v
                            elif v > new_second:
                                new_second = v
                        if (new_max + 1e-12 < base_max) or (abs(new_max - base_max) <= 1e-12 and new_second + 1e-12 < base_second):
                            placement[g1][i_idx], placement[g2][j_idx] = placement[g2][j_idx], placement[g1][i_idx]
                            load[g1], mem[g1] = l1, r1
                            load[g2], mem[g2] = l2, r2
                            improved = True
                            break
                    if improved:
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
