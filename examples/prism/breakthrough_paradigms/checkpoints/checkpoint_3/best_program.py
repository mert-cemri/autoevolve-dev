GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    ms = sorted(models, key=lambda m: m.req_rate/m.slo, reverse=True)
    pl = {i: [] for i in range(gpu_num)}
    mem = [GPU_MEM_SIZE]*gpu_num
    load = [0.0]*gpu_num
    for m in ms:
        a = m.req_rate/m.slo
        s = m.model_size
        best = None
        bestv = float('inf')
        for i in range(gpu_num):
            if s <= mem[i]:
                mx = 0.0
                for j in range(gpu_num):
                    if j == i:
                        d = mem[j]-s
                        v = (load[j]+a)/d if d > 0 else float('inf')
                    else:
                        d = mem[j]
                        v = load[j]/d if d > 0 else float('inf')
                    if v > mx:
                        mx = v
                    if mx >= bestv:
                        break
                if mx < bestv:
                    bestv = mx
                    best = i
        if best is None:
            best = max(range(gpu_num), key=lambda k: mem[k])
            if s > mem[best]:
                raise ValueError("No fit")
        pl[best].append(m)
        load[best] += a
        mem[best] -= s
    return pl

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
