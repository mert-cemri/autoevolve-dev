GPU_MEM_SIZE = 80 # GB

# EVOLVE-BLOCK-START

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.

    Uses a multi-start best-fit decreasing heuristic followed by local search
    (move/swap) optimization to reduce the estimated maximum KVPR.

    Args:
        gpu_num: Number of GPUs
        models: List of models to place

    Returns:
        A placement of models to GPUs
    """

    # Helpers
    def r_over_s(m):
        return m.req_rate / m.slo if m.slo != 0 else float('inf')

    def estimate_kvpr(rem_list, req_list):
        max_kv = 0.0
        for rem, req in zip(rem_list, req_list):
            if rem <= 0:
                if req > 0:
                    return float('inf')
                else:
                    kv = 0.0
            else:
                kv = req / rem
            if kv > max_kv:
                max_kv = kv
        return max_kv

    def empty_state():
        return {gid: [] for gid in range(gpu_num)}, [GPU_MEM_SIZE] * gpu_num, [0.0] * gpu_num

    def attempt_bfd(order):
        placement, rem, req = empty_state()
        for m in order:
            # Best-fit by memory: choose GPU that leaves minimal remaining memory after placing m
            best_gid = None
            best_rem_after = None
            for gid in range(gpu_num):
                if m.model_size <= rem[gid]:
                    rem_after = rem[gid] - m.model_size
                    if best_rem_after is None or rem_after < best_rem_after:
                        best_rem_after = rem_after
                        best_gid = gid
            if best_gid is None:
                return None, None, None, m, rem  # failure
            placement[best_gid].append(m)
            rem[best_gid] -= m.model_size
            req[best_gid] += r_over_s(m)
        return placement, rem, req, None, None

    def clone_state(placement, rem, req):
        return {k: list(v) for k, v in placement.items()}, list(rem), list(req)

    def local_improve(placement, rem, req, max_iters=1000):
        # Iteratively perform best improving move or swap focused on worst GPU
        for _ in range(max_iters):
            # Compute current KVPR per GPU
            kv_list = []
            for gid in range(gpu_num):
                if rem[gid] <= 0:
                    kv = float('inf') if req[gid] > 0 else 0.0
                else:
                    kv = req[gid] / rem[gid]
                kv_list.append(kv)

            current_max = max(kv_list)
            worst_gid = max(range(gpu_num), key=lambda g: kv_list[g])

            best_new_max = current_max
            best_action = None  # ('move', m, src, dst) or ('swap', m1, g1, m2, g2)

            # Try moves out of worst_gid
            for m in placement[worst_gid]:
                m_size = m.model_size
                m_req = r_over_s(m)
                for dst in range(gpu_num):
                    if dst == worst_gid:
                        continue
                    if m_size <= rem[dst]:
                        # simulate move
                        rem_w_after = rem[worst_gid] + m_size
                        req_w_after = req[worst_gid] - m_req
                        rem_d_after = rem[dst] - m_size
                        req_d_after = req[dst] + m_req

                        kv_w_after = (float('inf') if rem_w_after <= 0 and req_w_after > 0
                                      else (0.0 if rem_w_after <= 0 else req_w_after / rem_w_after))
                        kv_d_after = (float('inf') if rem_d_after <= 0 and req_d_after > 0
                                      else (0.0 if rem_d_after <= 0 else req_d_after / rem_d_after))

                        new_max = max(kv_d_after, kv_w_after, *[kv_list[g] for g in range(gpu_num) if g not in (worst_gid, dst)])
                        if new_max + 1e-12 < best_new_max:
                            best_new_max = new_max
                            best_action = ('move', m, worst_gid, dst)

            # Try swaps between worst_gid and others
            for other in range(gpu_num):
                if other == worst_gid:
                    continue
                for m1 in placement[worst_gid]:
                    s1 = m1.model_size
                    r1 = r_over_s(m1)
                    for m2 in placement[other]:
                        s2 = m2.model_size
                        r2 = r_over_s(m2)
                        # Check feasibility after swap
                        if s2 <= rem[worst_gid] + s1 and s1 <= rem[other] + s2:
                            rem_w_after = rem[worst_gid] + s1 - s2
                            req_w_after = req[worst_gid] - r1 + r2
                            rem_o_after = rem[other] + s2 - s1
                            req_o_after = req[other] - r2 + r1

                            kv_w_after = (float('inf') if rem_w_after <= 0 and req_w_after > 0
                                          else (0.0 if rem_w_after <= 0 else req_w_after / rem_w_after))
                            kv_o_after = (float('inf') if rem_o_after <= 0 and req_o_after > 0
                                          else (0.0 if rem_o_after <= 0 else req_o_after / rem_o_after))

                            new_max = max(kv_w_after, kv_o_after, *[kv_list[g] for g in range(gpu_num) if g not in (worst_gid, other)])
                            if new_max + 1e-12 < best_new_max:
                                best_new_max = new_max
                                best_action = ('swap', m1, worst_gid, m2, other)

            if best_action is None:
                break  # no improving move
            # Apply best action
            if best_action[0] == 'move':
                _, m, src, dst = best_action
                placement[src].remove(m)
                placement[dst].append(m)
                rem[src] += m.model_size
                req[src] -= r_over_s(m)
                rem[dst] -= m.model_size
                req[dst] += r_over_s(m)
            else:
                _, m1, g1, m2, g2 = best_action
                placement[g1].remove(m1)
                placement[g2].remove(m2)
                placement[g1].append(m2)
                placement[g2].append(m1)
                # update states
                rem[g1] += m1.model_size - m2.model_size
                req[g1] += r_over_s(m2) - r_over_s(m1)
                rem[g2] += m2.model_size - m1.model_size
                req[g2] += r_over_s(m1) - r_over_s(m2)

        return placement, rem, req

    # Generate multiple initial orderings
    orderings = [
        sorted(models, key=lambda m: m.model_size, reverse=True),              # size desc (BFD classic)
        sorted(models, key=lambda m: m.model_size),                            # size asc
        sorted(models, key=lambda m: r_over_s(m), reverse=True),               # r/s desc
        sorted(models, key=lambda m: r_over_s(m)),                             # r/s asc
        sorted(models, key=lambda m: (r_over_s(m) / max(m.model_size, 1e-9)), reverse=True),  # density desc
    ]

    best_solution = None
    best_cost = float('inf')
    last_fail_info = None

    for order in orderings:
        placement, rem, req, failed_model, fail_rem = attempt_bfd(order)
        if placement is None:
            last_fail_info = (failed_model, fail_rem)
            continue
        # Local improvement
        placement, rem, req = local_improve(placement, rem, req, max_iters=200)
        cost = estimate_kvpr(rem, req)
        if cost < best_cost:
            best_cost = cost
            best_solution = placement

    if best_solution is None:
        # No feasible placement found in any heuristic attempt
        if last_fail_info is not None:
            fm, fr = last_fail_info
            raise ValueError(
                f"Unable to place model of size {fm.model_size} GB on any GPU. "
                f"Remaining per-GPU memory: {fr}"
            )
        else:
            # Fallback generic error
            raise ValueError("Unable to place models with given GPU resources.")

    return best_solution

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