GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Greedy-by-density initialization + local-search moves/swaps to minimize max KVPR.
    KVPR(g) = sum(req/slo on g) / (GPU_MEM_SIZE - sum(size on g))
    """
    from itertools import combinations

    def safe_ratio(num, den):
        return num / den if den > 0 else float('inf')

    if gpu_num <= 0:
        return {}
    placement = {i: [] for i in range(gpu_num)}
    rem = [GPU_MEM_SIZE] * gpu_num
    wr = [0.0] * gpu_num

    # Strong greedy initialization by density
    eps = 1e-9
    models_sorted = sorted(
        models,
        key=lambda m: ((m.req_rate / m.slo) / max(eps, m.model_size), m.req_rate / m.slo, m.model_size),
        reverse=True
    )

    def kvpr(i):
        return safe_ratio(wr[i], rem[i])

    for m in models_sorted:
        a = m.req_rate / m.slo
        b = m.model_size
        best_idx, best_max, best_self, best_rem = None, float('inf'), float('inf'), -1
        curr = [kvpr(i) for i in range(gpu_num)]
        for i in range(gpu_num):
            if b <= rem[i]:
                new_rem = rem[i] - b
                cand_self = safe_ratio(wr[i] + a, new_rem)
                others_max = max((curr[j] for j in range(gpu_num) if j != i), default=0.0)
                cand_max = max(cand_self, others_max)
                if (cand_max < best_max or
                    (cand_max == best_max and cand_self < best_self) or
                    (cand_max == best_max and cand_self == best_self and new_rem > best_rem)):
                    best_idx, best_max, best_self, best_rem = i, cand_max, cand_self, new_rem
        if best_idx is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {rem}"
            )
        placement[best_idx].append(m)
        wr[best_idx] += a
        rem[best_idx] -= b

    # Iterative local-search: moves and swaps to reduce global max KVPR
    def global_max_kvpr():
        return max((kvpr(i) for i in range(gpu_num)), default=0.0)

    MAX_ITERS = 50
    MAX_CHECKS = 2000
    tiny = 1e-12

    for _ in range(MAX_ITERS):
        if gpu_num <= 1:
            break
        improved = False
        checks = 0
        cur_max = global_max_kvpr()
        order = sorted(range(gpu_num), key=lambda i: kvpr(i), reverse=True)

        # Try single-model moves from hot GPUs
        for g in order:
            if not placement[g]:
                continue
            cand_models = sorted(placement[g], key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)
            for m in cand_models:
                if checks >= MAX_CHECKS:
                    break
                a = m.req_rate / m.slo
                b = m.model_size
                for j in range(gpu_num):
                    if j == g or b > rem[j]:
                        continue
                    new_rem_g, new_wr_g = rem[g] + b, wr[g] - a
                    new_rem_j, new_wr_j = rem[j] - b, wr[j] + a
                    if new_rem_j <= 0:
                        continue
                    cand_g = safe_ratio(new_wr_g, new_rem_g)
                    cand_j = safe_ratio(new_wr_j, new_rem_j)
                    others_max = 0.0
                    for k in range(gpu_num):
                        if k != g and k != j:
                            kv = safe_ratio(wr[k], rem[k])
                            if kv > others_max:
                                others_max = kv
                    cand_max = max(cand_g, cand_j, others_max)
                    checks += 1
                    if cand_max + tiny < cur_max:
                        # apply move
                        placement[g].remove(m)
                        wr[g] -= a
                        rem[g] += b
                        placement[j].append(m)
                        wr[j] += a
                        rem[j] -= b
                        improved = True
                        break
                if improved or checks >= MAX_CHECKS:
                    break
            if improved or checks >= MAX_CHECKS:
                break
        if improved:
            continue

        # Try pairwise swaps between GPUs
        for g1, g2 in combinations(order, 2):
            if not placement[g1] or not placement[g2]:
                continue
            top1 = sorted(placement[g1], key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)[:min(3, len(placement[g1]))]
            top2 = sorted(placement[g2], key=lambda m: (m.req_rate / m.slo, m.model_size), reverse=True)[:min(3, len(placement[g2]))]
            for m1 in top1:
                a1, b1 = m1.req_rate / m1.slo, m1.model_size
                for m2 in top2:
                    if checks >= MAX_CHECKS:
                        break
                    a2, b2 = m2.req_rate / m2.slo, m2.model_size
                    new_rem1 = rem[g1] + b1 - b2
                    new_rem2 = rem[g2] + b2 - b1
                    if new_rem1 < 0 or new_rem2 < 0 or new_rem1 <= 0 or new_rem2 <= 0:
                        checks += 1
                        continue
                    new_wr1 = wr[g1] - a1 + a2
                    new_wr2 = wr[g2] - a2 + a1
                    cand1 = safe_ratio(new_wr1, new_rem1)
                    cand2 = safe_ratio(new_wr2, new_rem2)
                    others_max = 0.0
                    for k in range(gpu_num):
                        if k != g1 and k != g2:
                            kv = safe_ratio(wr[k], rem[k])
                            if kv > others_max:
                                others_max = kv
                    cand_max = max(cand1, cand2, others_max)
                    checks += 1
                    if cand_max + tiny < cur_max:
                        # commit swap
                        placement[g1].remove(m1)
                        placement[g2].remove(m2)
                        placement[g1].append(m2)
                        placement[g2].append(m1)
                        wr[g1], wr[g2] = new_wr1, new_wr2
                        rem[g1], rem[g2] = new_rem1, new_rem2
                        improved = True
                        break
                if improved or checks >= MAX_CHECKS:
                    break
            if improved or checks >= MAX_CHECKS:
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
