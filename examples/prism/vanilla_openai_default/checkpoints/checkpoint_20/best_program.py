GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    # Greedy min-max placement + small local improvement
    eps = 1e-9
    INF = float('inf')
    def impact(m):
        r = m.req_rate / m.slo
        rem = GPU_MEM_SIZE - m.model_size
        return r / (rem if rem > eps else eps)
    ms = sorted(models, key=impact, reverse=True)

    plc = {i: [] for i in range(gpu_num)}
    mem = [GPU_MEM_SIZE] * gpu_num
    rr = [0.0] * gpu_num

    for m in ms:
        base = [(rr[i] / mem[i]) if mem[i] > eps else INF for i in range(gpu_num)]
        best, bmax, brem = None, INF, -1.0
        for i in range(gpu_num):
            if m.model_size <= mem[i]:
                rem = mem[i] - m.model_size
                kv = (rr[i] + m.req_rate / m.slo) / (rem if rem > eps else eps)
                om = max(base[:i] + base[i+1:]) if gpu_num > 1 else 0.0
                pm = max(kv, om)
                if pm < bmax or (pm == bmax and rem > brem):
                    best, bmax, brem = i, pm, rem
        if best is None:
            raise ValueError(f"Unable to place model of size {m.model_size} GB on any GPU. Remaining per-GPU memory: {mem}")
        plc[best].append(m); rr[best] += m.req_rate / m.slo; mem[best] -= m.model_size

    def kvs():
        return [(rr[i] / mem[i]) if mem[i] > eps else INF for i in range(gpu_num)]

    for _ in range(2):
        k = kvs()
        worst = max(range(gpu_num), key=lambda i: k[i])
        cur = max(k)
        improved = False
        for m in sorted(plc[worst], key=lambda x: x.req_rate / x.slo, reverse=True):
            radd = m.req_rate / m.slo
            sz = m.model_size
            for j in range(gpu_num):
                if j == worst or sz > mem[j]:
                    continue
                new_rr_w, new_mem_w = rr[worst] - radd, mem[worst] + sz
                new_rr_j, new_mem_j = rr[j] + radd, mem[j] - sz
                kv_w = new_rr_w / new_mem_w if new_mem_w > eps else INF
                kv_j = new_rr_j / new_mem_j if new_mem_j > eps else INF
                other = max([k[i] for i in range(gpu_num) if i != worst and i != j], default=0.0)
                new_max = max(kv_w, kv_j, other)
                if new_max + 1e-12 < cur:
                    plc[worst].remove(m); plc[j].append(m)
                    rr[worst] -= radd; mem[worst] += sz
                    rr[j] += radd; mem[j] -= sz
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return plc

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
