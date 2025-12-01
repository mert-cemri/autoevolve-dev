GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a placement that minimizes the maximum KVPR across GPUs.
    Multi-start initialization + local search (moves and swaps).
    """
    eps = 1e-12

    def w(m):
        return m.req_rate / m.slo

    def kvpr_val(rem, wsum):
        if wsum <= 0:
            return 0.0
        d = rem if rem > 0 else eps
        return wsum / d

    def run_local_search(placement, remaining, wrr):
        def kvprs():
            return [kvpr_val(remaining[i], wrr[i]) for i in range(gpu_num)]

        def apply_move(src, dst, m):
            ms, mw = m.model_size, w(m)
            placement[src].remove(m)
            placement[dst].append(m)
            remaining[src] += ms
            remaining[dst] -= ms
            wrr[src] -= mw
            wrr[dst] += mw

        def apply_swap(a, b, ma, mb):
            msa, mwa = ma.model_size, w(ma)
            msb, mwb = mb.model_size, w(mb)
            placement[a].remove(ma); placement[b].remove(mb)
            placement[a].append(mb); placement[b].append(ma)
            remaining[a] += msa - msb; remaining[b] += msb - msa
            wrr[a] += -mwa + mwb;    wrr[b] += -mwb + mwa

        kv = kvprs()
        max_iters = max(50, 4 * len(models))
        for _ in range(max_iters):
            worst = max(range(gpu_num), key=lambda i: (kv[i], -remaining[i], i))
            cur_max = kv[worst]
            improved = False
            best_gain = 0.0
            best = None  # ("move", src, dst, m) or ("swap", a, b, ma, mb)

            src_models = sorted(placement[worst], key=lambda m: (w(m), m.model_size), reverse=True)

            # Try moves
            for m in src_models:
                ms, mw = m.model_size, w(m)
                for dst in range(gpu_num):
                    if dst == worst or ms > remaining[dst]:
                        continue
                    src_rem_new = remaining[worst] + ms
                    dst_rem_new = remaining[dst] - ms
                    src_w_new = wrr[worst] - mw
                    dst_w_new = wrr[dst] + mw
                    kv_src_new = kvpr_val(src_rem_new, src_w_new)
                    kv_dst_new = kvpr_val(dst_rem_new, dst_w_new)
                    tmp_max = max(kv_src_new, kv_dst_new)
                    for i in range(gpu_num):
                        if i == worst or i == dst:
                            continue
                        if kv[i] > tmp_max:
                            tmp_max = kv[i]
                    gain = cur_max - tmp_max
                    if gain > best_gain + 1e-15:
                        best_gain = gain
                        best = ("move", worst, dst, m)

            # Try swaps if no move helps
            if best is None:
                for other in range(gpu_num):
                    if other == worst or not placement[other]:
                        continue
                    other_models = sorted(placement[other], key=lambda m: (w(m), m.model_size), reverse=True)
                    for ma in src_models:
                        msa, mwa = ma.model_size, w(ma)
                        for mb in other_models:
                            msb, mwb = mb.model_size, w(mb)
                            if (msa - msb) <= remaining[other] and (msb - msa) <= remaining[worst]:
                                src_rem_new = remaining[worst] + msa - msb
                                oth_rem_new = remaining[other] + msb - msa
                                src_w_new = wrr[worst] - mwa + mwb
                                oth_w_new = wrr[other] - mwb + mwa
                                kv_src_new = kvpr_val(src_rem_new, src_w_new)
                                kv_oth_new = kvpr_val(oth_rem_new, oth_w_new)
                                tmp_max = max(kv_src_new, kv_oth_new)
                                for i in range(gpu_num):
                                    if i == worst or i == other:
                                        continue
                                    if kv[i] > tmp_max:
                                        tmp_max = kv[i]
                                gain = cur_max - tmp_max
                                if gain > best_gain + 1e-15:
                                    best_gain = gain
                                    best = ("swap", worst, other, ma, mb)

            if best is not None and best_gain > 1e-15:
                if best[0] == "move":
                    _, s, d, m = best
                    apply_move(s, d, m)
                else:
                    _, a, b, ma, mb = best
                    apply_swap(a, b, ma, mb)
                kv = kvprs()
                improved = True

            if not improved:
                break

        return placement, remaining, wrr

    def build_initial(order_key, mode):
        placement = {i: [] for i in range(gpu_num)}
        remaining = [GPU_MEM_SIZE] * gpu_num
        wrr = [0.0] * gpu_num
        sorted_models = sorted(models, key=order_key, reverse=True)

        for m in sorted_models:
            ms, mw = m.model_size, w(m)
            best_gpu = None

            if mode == 0:
                # Best-Fit by memory, tie by kv slack then GPU id
                best_after, best_slack = None, None
                for gid in range(gpu_num):
                    if ms <= remaining[gid]:
                        after = remaining[gid] - ms
                        kv_slack = after - (wrr[gid] + mw)
                        if best_gpu is None or after < best_after or (after == best_after and (kv_slack > best_slack or (kv_slack == best_slack and gid < best_gpu))):
                            best_gpu, best_after, best_slack = gid, after, kv_slack

            elif mode == 1:
                # Greedy min-max KVPR placement for this item
                base = [kvpr_val(remaining[i], wrr[i]) for i in range(gpu_num)]
                best_max, best_after = None, None
                for gid in range(gpu_num):
                    if ms <= remaining[gid]:
                        dst_rem = remaining[gid] - ms
                        dst_w = wrr[gid] + mw
                        cand = kvpr_val(dst_rem, dst_w)
                        tmp_max = cand
                        for i in range(gpu_num):
                            if i != gid and base[i] > tmp_max:
                                tmp_max = base[i]
                        if best_gpu is None or tmp_max < best_max - 1e-15 or (abs(tmp_max - best_max) <= 1e-15 and (dst_rem > best_after or gid < best_gpu)):
                            best_gpu, best_max, best_after = gid, tmp_max, dst_rem

            else:
                # Worst-Fit by remaining memory, tie by lower resulting GPU KVPR then id
                best_rem, best_k = None, None
                for gid in range(gpu_num):
                    if ms <= remaining[gid]:
                        if best_gpu is None or remaining[gid] > best_rem:
                            best_gpu, best_rem = gid, remaining[gid]
                            best_k = kvpr_val(remaining[gid] - ms, wrr[gid] + mw)
                        elif remaining[gid] == best_rem:
                            k = kvpr_val(remaining[gid] - ms, wrr[gid] + mw)
                            if k < best_k - 1e-15 or (abs(k - best_k) <= 1e-15 and gid < best_gpu):
                                best_gpu, best_k = gid, k

            if best_gpu is None:
                raise ValueError(f"Unable to place model of size {ms} GB on any GPU. Remaining: {remaining}")

            placement[best_gpu].append(m)
            remaining[best_gpu] -= ms
            wrr[best_gpu] += mw

        return placement, remaining, wrr

    # Multiple initializations to escape poor local minima
    keys = [
        lambda m: (m.model_size, w(m)),
        lambda m: (w(m), m.model_size),
        lambda m: (w(m) / (m.model_size if m.model_size > 0 else eps), m.model_size),
        lambda m: (w(m) / (GPU_MEM_SIZE - m.model_size if GPU_MEM_SIZE - m.model_size > 0 else eps), w(m)),
    ]
    modes = [0, 1, 2]

    best_result = None
    best_max = None

    for key in keys:
        for mode in modes:
            init_p, init_r, init_w = build_initial(key, mode)
            p, r, wr = run_local_search(init_p, init_r[:], init_w[:])
            kv_max = max(kvpr_val(r[i], wr[i]) for i in range(gpu_num))
            if best_result is None or kv_max < best_max - 1e-15:
                best_result, best_max = p, kv_max

    return best_result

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