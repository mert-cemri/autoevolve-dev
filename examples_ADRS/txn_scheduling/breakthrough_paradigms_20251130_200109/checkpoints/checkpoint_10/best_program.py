# EVOLVE-BLOCK-START

import time
import random

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Find a near-optimal schedule that minimizes makespan.

    Strategy:
    - Multi-start greedy with full evaluation of candidate next txns
    - Light two-step lookahead on the best few candidates (beam=3)
    - Local improvement via adjacent swaps
    - Memoize prefix-cost evaluations to spend more time searching better orders

    Returns:
        Tuple of (lowest makespan, corresponding schedule)
    """
    num_txns = workload.num_txns

    # Cache for prefix sequence cost evaluations to avoid recomputation
    cost_cache = {}

    def seq_cost(seq):
        key = tuple(seq)
        c = cost_cache.get(key)
        if c is not None:
            return c
        c = workload.get_opt_seq_cost(seq)
        cost_cache[key] = c
        return c

    def greedy_with_lookahead(start_txn):
        # Build a schedule by choosing next txn that minimally increases makespan
        seq = [start_txn]
        remaining = list(range(num_txns))
        remaining.remove(start_txn)

        # For early steps, employ limited two-step lookahead; then pure greedy
        # Keep k best by one-step cost and break ties using best two-step extension
        k_beam = 4
        lookahead_steps = min(7, max(2, num_txns // 3))

        for step in range(num_txns - 1):
            best_t = None
            best_score = (float("inf"), float("inf"))  # (one_step, two_step)
            # Evaluate one-step costs for all candidates
            one_step_scores = []
            for t in remaining:
                c1 = seq_cost(seq + [t])
                one_step_scores.append((c1, t))
            # Sort by one-step cost and consider top-k candidates for lookahead
            one_step_scores.sort(key=lambda x: x[0])
            candidates = one_step_scores[:min(k_beam, len(one_step_scores))]

            if step < lookahead_steps and len(remaining) >= 2:
                # Break ties using best two-step extension
                for c1, t in candidates:
                    min_two = float("inf")
                    for u in remaining:
                        if u == t:
                            continue
                        c2 = seq_cost(seq + [t, u])
                        if c2 < min_two:
                            min_two = c2
                    score = (c1, min_two)
                    if score < best_score:
                        best_score = score
                        best_t = t
            else:
                # Pure greedy on one-step cost
                best_t = candidates[0][1]

            seq.append(best_t)
            remaining.remove(best_t)

        return seq_cost(seq), seq

    def local_adjacent_swaps(seq, max_passes=2, insertion_window=5, random_swaps=20):
        # Improve schedule via:
        # 1) Adjacent swaps
        # 2) Local insertion moves within a small window
        # 3) Limited random non-adjacent 2-swaps with quick local repair
        best_seq = list(seq)
        best_cost = seq_cost(best_seq)
        n = len(best_seq)

        # 1) Adjacent swap passes
        for _ in range(max_passes):
            improved = False
            i = 0
            while i < n - 1:
                cand = best_seq[:]
                cand[i], cand[i + 1] = cand[i + 1], cand[i]
                c = seq_cost(cand)
                if c < best_cost:
                    best_cost = c
                    best_seq = cand
                    improved = True
                    if i > 0:
                        i -= 1
                        continue
                i += 1
            if not improved:
                break

        # 2) Local insertion moves (restricted window)
        if insertion_window > 0 and n > 2:
            improved = True
            while improved:
                improved = False
                n = len(best_seq)
                for i in range(n):
                    x = best_seq[i]
                    base = best_seq[:i] + best_seq[i + 1:]
                    lo = max(0, i - insertion_window)
                    hi = min(n - 1, i + insertion_window)
                    for j in range(lo, hi + 1):
                        cand = base[:j] + [x] + base[j:]
                        c = seq_cost(cand)
                        if c < best_cost:
                            best_cost = c
                            best_seq = cand
                            improved = True
                            break
                    if improved:
                        break

        # 3) Limited random non-adjacent swaps with quick local repair
        for _ in range(random_swaps):
            if len(best_seq) < 2:
                break
            i, j = random.sample(range(len(best_seq)), 2)
            if i > j:
                i, j = j, i
            cand = best_seq[:]
            cand[i], cand[j] = cand[j], cand[i]
            c = seq_cost(cand)
            if c < best_cost:
                best_cost = c
                best_seq = cand
                # Quick local repair around the affected region
                k_start = max(0, i - 1)
                k_end = min(len(best_seq) - 2, j + 1)
                k = k_start
                while k <= k_end:
                    cand2 = best_seq[:]
                    cand2[k], cand2[k + 1] = cand2[k + 1], cand2[k]
                    c2 = seq_cost(cand2)
                    if c2 < best_cost:
                        best_cost = c2
                        best_seq = cand2
                        if k > 0:
                            k -= 1
                            continue
                    k += 1

        return best_cost, best_seq

    def multi_start_search():
        best_overall_cost = float("inf")
        best_overall_seq = None

        # Score all single-transaction starts; favor promising ones
        all_txns = list(range(num_txns))
        start_scores = []
        for t in all_txns:
            start_scores.append((seq_cost([t]), t))
        start_scores.sort(key=lambda x: x[0])

        # Select top-K starts plus a few random ones for diversity
        k = max(3, int(num_seqs) if isinstance(num_seqs, int) else 3)
        top_starts = [t for _, t in start_scores[:min(k, num_txns)]]

        # Add up to 2 random distinct starts not already chosen
        pool = [t for t in all_txns if t not in top_starts]
        random.shuffle(pool)
        extra = pool[:min(2, max(0, num_txns - len(top_starts)))]
        starts = top_starts + extra

        # If num_seqs >= num_txns use all starts (ordered by single cost)
        if isinstance(num_seqs, int) and num_seqs >= num_txns:
            starts = [t for _, t in start_scores]

        for s in starts:
            c_g, seq_g = greedy_with_lookahead(s)
            c_l, seq_l = local_adjacent_swaps(seq_g, max_passes=2, insertion_window=4, random_swaps=12)
            if c_l < best_overall_cost:
                best_overall_cost = c_l
                best_overall_seq = seq_l

        # Final polishing on the best found sequence with slightly wider insertion window
        if best_overall_seq is not None:
            c_f, s_f = local_adjacent_swaps(best_overall_seq, max_passes=1, insertion_window=6, random_swaps=8)
            if c_f < best_overall_cost:
                best_overall_cost, best_overall_seq = c_f, s_f

        # As a fallback (shouldn't happen), create a sequential order
        if best_overall_seq is None:
            best_overall_seq = list(range(num_txns))
            best_overall_cost = seq_cost(best_overall_seq)

        return best_overall_cost, best_overall_seq

    return multi_start_search()

# EVOLVE-BLOCK-END

def get_random_costs():
    start_time = time.time()
    workload_size = 100
    workload = Workload(WORKLOAD_1)

    makespan1, schedule1 = get_best_schedule(workload, 10)
    cost1 = workload.get_opt_seq_cost(schedule1)

    workload2 = Workload(WORKLOAD_2)
    makespan2, schedule2 = get_best_schedule(workload2, 10)
    cost2 = workload2.get_opt_seq_cost(schedule2)

    workload3 = Workload(WORKLOAD_3)
    makespan3, schedule3 = get_best_schedule(workload3, 10)
    cost3 = workload3.get_opt_seq_cost(schedule3)
    print(cost1, cost2, cost3)
    return cost1 + cost2 + cost3, [schedule1, schedule2, schedule3], time.time() - start_time


if __name__ == "__main__":
    makespan, schedule, time = get_random_costs()
    print(f"Makespan: {makespan}, Time: {time}")
