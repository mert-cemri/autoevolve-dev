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

    # Helper to get per-model weight for KVPR contribution
    def model_weight(m):
        return m.req_rate / m.slo

    # Best-Fit Decreasing by memory size (different from original greedy by ratio)
    # Then iterative local search to reduce max KVPR
    # 1) Initialize per-GPU states
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    remaining = [GPU_MEM_SIZE for _ in range(gpu_num)]
    wrr = [0.0 for _ in range(gpu_num)]  # sum of r_j / s_j per GPU

    # 2) Preliminary memory feasibility and initial packing using Best-Fit Decreasing by size
    #    Ties broken by smaller resulting KV slack and then by GPU id for determinism.
    # Sort primarily by model_size desc; tie-breaker by weight desc.
    sorted_models = sorted(
        models,
        key=lambda m: (m.model_size, model_weight(m)),
        reverse=True,
    )

    for m in sorted_models:
        ms = m.model_size
        mw = model_weight(m)

        best_gpu = None
        best_after_rem = None
        best_kv_slack = None

        for gid in range(gpu_num):
            if ms <= remaining[gid]:
                after_rem = remaining[gid] - ms
                # Slack proxy: larger remaining memory relative to weight is better,
                # but for best-fit we want minimal after_rem; use kv_slack to break ties.
                kv_slack = after_rem - (wrr[gid] + mw)  # heuristic
                if best_gpu is None:
                    best_gpu = gid
                    best_after_rem = after_rem
                    best_kv_slack = kv_slack
                else:
                    if after_rem < best_after_rem:
                        best_gpu = gid
                        best_after_rem = after_rem
                        best_kv_slack = kv_slack
                    elif after_rem == best_after_rem:
                        if kv_slack > best_kv_slack:
                            best_gpu = gid
                            best_after_rem = after_rem
                            best_kv_slack = kv_slack
                        elif kv_slack == best_kv_slack and gid < best_gpu:
                            best_gpu = gid
                            best_after_rem = after_rem
                            best_kv_slack = kv_slack

        if best_gpu is None:
            raise ValueError(
                f"Unable to place model of size {m.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {remaining}"
            )

        placement[best_gpu].append(m)
        remaining[best_gpu] -= ms
        wrr[best_gpu] += mw

    # 3) Iterative local search to minimize max KVPR
    eps = 1e-12

    def kvpr_of(gid):
        denom = remaining[gid] if remaining[gid] > 0 else eps
        return wrr[gid] / denom if wrr[gid] > 0 else 0.0

    def current_kvpr_list():
        return [kvpr_of(i) for i in range(gpu_num)]

    def apply_move(src, dst, m):
        # Move model m from src to dst (assumed feasible)
        ms = m.model_size
        mw = model_weight(m)

        placement[src].remove(m)
        placement[dst].append(m)
        remaining[src] += ms
        remaining[dst] -= ms
        wrr[src] -= mw
        wrr[dst] += mw

    def apply_swap(a, b, ma, mb):
        # Swap model ma from a with mb from b (assumed feasible)
        msa, mwa = ma.model_size, model_weight(ma)
        msb, mwb = mb.model_size, model_weight(mb)

        placement[a].remove(ma)
        placement[b].remove(mb)
        placement[a].append(mb)
        placement[b].append(ma)

        remaining[a] += msa - msb
        remaining[b] += msb - msa
        wrr[a] += -mwa + mwb
        wrr[b] += -mwb + mwa

    max_iters = max(50, 5 * len(models))
    kvprs = current_kvpr_list()
    for _ in range(max_iters):
        # Identify the GPU with maximum KVPR
        worst_gid = max(range(gpu_num), key=lambda i: (kvprs[i], -remaining[i], i))
        current_max = kvprs[worst_gid]

        improved = False
        best_improvement = 0.0
        best_action = None  # ("move", src, dst, model) or ("swap", a, b, ma, mb)

        # Try single-model moves from worst to others
        # Iterate models with highest weight first
        src_models_sorted = sorted(
            placement[worst_gid],
            key=lambda m: (model_weight(m), m.model_size),
            reverse=True,
        )
        for m in src_models_sorted:
            ms = m.model_size
            mw = model_weight(m)
            for dst in range(gpu_num):
                if dst == worst_gid:
                    continue
                if ms <= remaining[dst]:
                    # Evaluate effect
                    src_rem_new = remaining[worst_gid] + ms
                    dst_rem_new = remaining[dst] - ms
                    src_wrr_new = wrr[worst_gid] - mw
                    dst_wrr_new = wrr[dst] + mw

                    # Compute new kvprs only for affected GPUs
                    def kvpr_val(rem, w):
                        denom = rem if rem > 0 else eps
                        return w / denom if w > 0 else 0.0

                    kv_src_new = kvpr_val(src_rem_new, src_wrr_new)
                    kv_dst_new = kvpr_val(dst_rem_new, dst_wrr_new)

                    # Max across GPUs considering only changed indices
                    tmp_max = max(kv_src_new, kv_dst_new)
                    # Other GPUs unchanged
                    for i in range(gpu_num):
                        if i == worst_gid or i == dst:
                            continue
                        if kvprs[i] > tmp_max:
                            tmp_max = kvprs[i]

                    improvement = current_max - tmp_max
                    if improvement > best_improvement + 1e-15:
                        best_improvement = improvement
                        best_action = ("move", worst_gid, dst, m)

        # If no good move, try pairwise swaps between worst and others
        if best_action is None:
            for other in range(gpu_num):
                if other == worst_gid or not placement[other]:
                    continue

                other_models_sorted = sorted(
                    placement[other],
                    key=lambda m: (model_weight(m), m.model_size),
                    reverse=True,
                )
                for ma in src_models_sorted:
                    msa = ma.model_size
                    mwa = model_weight(ma)
                    for mb in other_models_sorted:
                        msb = mb.model_size
                        mwb = model_weight(mb)

                        # Feasibility by memory
                        if (msa - msb) <= remaining[other] and (msb - msa) <= remaining[worst_gid]:
                            # Evaluate swap
                            src_rem_new = remaining[worst_gid] + msa - msb
                            oth_rem_new = remaining[other] + msb - msa
                            src_wrr_new = wrr[worst_gid] - mwa + mwb
                            oth_wrr_new = wrr[other] - mwb + mwa

                            def kvpr_val(rem, w):
                                denom = rem if rem > 0 else eps
                                return w / denom if w > 0 else 0.0

                            kv_src_new = kvpr_val(src_rem_new, src_wrr_new)
                            kv_oth_new = kvpr_val(oth_rem_new, oth_wrr_new)

                            tmp_max = max(kv_src_new, kv_oth_new)
                            for i in range(gpu_num):
                                if i == worst_gid or i == other:
                                    continue
                                if kvprs[i] > tmp_max:
                                    tmp_max = kvprs[i]

                            improvement = current_max - tmp_max
                            if improvement > best_improvement + 1e-15:
                                best_improvement = improvement
                                best_action = ("swap", worst_gid, other, ma, mb)

        # Apply best action if any improvement found
        if best_action is not None and best_improvement > 1e-15:
            if best_action[0] == "move":
                _, src, dst, m = best_action
                apply_move(src, dst, m)
            else:
                _, a, b, ma, mb = best_action
                apply_swap(a, b, ma, mb)
            # Update kvprs
            kvprs = current_kvpr_list()
            improved = True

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