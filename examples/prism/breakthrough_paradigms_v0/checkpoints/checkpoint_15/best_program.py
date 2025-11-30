GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Place models to minimize the resulting max KVPR while fitting memory.
    Implements a greedy baseline followed by discrete local search with
    single moves and pairwise swaps to reduce the global maximum KVPR.
    """
    EPS = 1e-9
    M = GPU_MEM_SIZE
    if gpu_num <= 0:
        return {}

    # Greedy initialization: prioritize models with highest standalone KVPR impact
    sorted_models = sorted(
        models,
        key=lambda m: (m.req_rate / m.slo) / max(M - m.model_size, 1e-9),
        reverse=True,
    )
    placement = {i: [] for i in range(gpu_num)}
    mem = [M] * gpu_num                 # remaining memory
    load = [0.0] * gpu_num              # sum(req_rate/slo) per GPU

    for m in sorted_models:
        a = m.req_rate / m.slo
        # Current per-GPU KVPR snapshot
        cur = [(load[i] / (mem[i] if mem[i] > EPS else EPS)) for i in range(gpu_num)]
        best = None
        best_val = float("inf")

        for i in range(gpu_num):
            if m.model_size <= mem[i] and mem[i] > 0:
                den = mem[i] - m.model_size
                new_k = (load[i] + a) / (den if den > EPS else EPS)
                # global max if placed on i
                mo = 0.0
                for j in range(gpu_num):
                    if j == i:
                        continue
                    if cur[j] > mo:
                        mo = cur[j]
                cand = new_k if new_k > mo else mo
                if cand < best_val:
                    best_val = cand
                    best = i

        if best is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. Remaining per-GPU memory: {mem}"
            )

        placement[best].append(m)
        load[best] += a
        mem[best] -= m.model_size

    # Local search: discrete improvements via moves and pairwise swaps (minimize max KVPR)
    def kvpr_idx(i, l_arr, m_arr):
        return l_arr[i] / (m_arr[i] if m_arr[i] > EPS else EPS)

    def global_max_kvpr(l_arr, m_arr):
        mx = 0.0
        for i in range(gpu_num):
            k = kvpr_idx(i, l_arr, m_arr)
            if k > mx:
                mx = k
        return mx

    current_max = global_max_kvpr(load, mem)
    max_iters = 50

    for _ in range(max_iters):
        improved = False

        # Prioritize GPUs with higher KVPR to move/swap from the most pressured ones
        order = sorted(range(gpu_num), key=lambda i: kvpr_idx(i, load, mem), reverse=True)

        for g1 in order:
            if not placement[g1]:
                continue

            # Iterate over a copy to avoid iterator invalidation on mutations
            for m in list(placement[g1]):
                a = m.req_rate / m.slo
                s = m.model_size

                # Try moving m to another GPU
                for g2 in range(gpu_num):
                    if g2 == g1:
                        continue
                    if s <= mem[g2]:
                        # projected states for g1 and g2
                        l1 = load[g1] - a
                        m1 = mem[g1] + s
                        l2 = load[g2] + a
                        m2 = mem[g2] - s

                        # compute new global max KVPR
                        new_max = 0.0
                        for i in range(gpu_num):
                            if i == g1:
                                k = l1 / (m1 if m1 > EPS else EPS)
                            elif i == g2:
                                k = l2 / (m2 if m2 > EPS else EPS)
                            else:
                                k = load[i] / (mem[i] if mem[i] > EPS else EPS)
                            if k > new_max:
                                new_max = k

                        if new_max + 1e-12 < current_max:
                            # apply move
                            placement[g1].remove(m)
                            placement[g2].append(m)
                            load[g1], mem[g1] = l1, m1
                            load[g2], mem[g2] = l2, m2
                            current_max = new_max
                            improved = True
                            break  # restart search after improvement
                if improved:
                    break

                # Try pairwise swaps: swap m on g1 with n on g2
                best_swap = None
                best_swap_max = current_max
                for g2 in range(gpu_num):
                    if g2 == g1 or not placement[g2]:
                        continue
                    for n in placement[g2]:
                        b = n.req_rate / n.slo
                        t = n.model_size
                        # Memory feasibility after swap
                        new_mem_g1 = mem[g1] + s - t
                        new_mem_g2 = mem[g2] + t - s
                        if new_mem_g1 < 0 or new_mem_g2 < 0:
                            continue

                        l1 = load[g1] - a + b
                        l2 = load[g2] - b + a

                        new_max = 0.0
                        for i in range(gpu_num):
                            if i == g1:
                                k = l1 / (new_mem_g1 if new_mem_g1 > EPS else EPS)
                            elif i == g2:
                                k = l2 / (new_mem_g2 if new_mem_g2 > EPS else EPS)
                            else:
                                k = load[i] / (mem[i] if mem[i] > EPS else EPS)
                            if k > new_max:
                                new_max = k

                        if new_max + 1e-12 < best_swap_max:
                            best_swap_max = new_max
                            best_swap = (g2, n, l1, l2, new_mem_g1, new_mem_g2)

                if best_swap is not None:
                    g2, n, l1, l2, new_mem_g1, new_mem_g2 = best_swap
                    # apply swap
                    placement[g1].remove(m)
                    placement[g2].remove(n)
                    placement[g1].append(n)
                    placement[g2].append(m)
                    load[g1], mem[g1] = l1, new_mem_g1
                    load[g2], mem[g2] = l2, new_mem_g2
                    current_max = best_swap_max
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
