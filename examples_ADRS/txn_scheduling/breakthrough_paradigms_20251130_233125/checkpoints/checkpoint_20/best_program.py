# EVOLVE-BLOCK-START

import time
import random

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Find a near-optimal schedule using:
    - Cached evaluation of partial/complete sequences
    - Multi-start construction with limited beam search + lookahead
    - Local improvement via adjacent swaps, small-window reinsertion, limited block moves and 2-opt
    - Pairwise-preference global ranking seed
    The objective minimized is workload.get_opt_seq_cost (makespan).
    """
    n = workload.num_txns

    # Simple memoization to reduce duplicate evaluations
    eval_cache = {}

    def evaluate(seq):
        key = tuple(seq)
        c = eval_cache.get(key)
        if c is not None:
            return c
        c = workload.get_opt_seq_cost(seq)
        # bounded cache to avoid memory blow-up (raised limit to improve reuse)
        if len(eval_cache) >= 40000:
            # Evict a handful of older entries deterministically
            for _ in range(500):
                try:
                    eval_cache.pop(next(iter(eval_cache)))
                except StopIteration:
                    break
        eval_cache[key] = c
        return c

    def build_ranked_sequence():
        # Build a global ranking using pairwise preferences from length-2 evaluations.
        # Prefer i before j if evaluate([i, j]) < evaluate([j, i]).
        if n == 0 or n > 60:
            return None
        # Compute pairwise costs once
        pair_cost = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                pair_cost[i][j] = evaluate([i, j])
        # Preference weight: w[i][j] positive means i should precede j
        w = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                w[i][j] = float(pair_cost[j][i]) - float(pair_cost[i][j])

        remaining = set(range(n))
        seq = []
        # Greedy score accumulation ordering (similar to minimum feedback arc heuristic)
        while remaining:
            best_i = None
            best_score = None
            for i in remaining:
                s = 0.0
                for j in remaining:
                    if j == i:
                        continue
                    s += w[i][j]
                if best_score is None or s > best_score:
                    best_score = s
                    best_i = i
            seq.append(best_i)
            remaining.remove(best_i)
        return seq

    def greedy_sequence(start=None):
        # Greedy best-first with small lookahead near the end.
        if start is None:
            start = random.randint(0, n - 1)
        seq = [start]
        remaining = [i for i in range(n) if i != start]

        while remaining:
            # Evaluate all single-step candidates
            single_costs = [(evaluate(seq + [t]), t) for t in remaining]
            single_costs.sort()
            best_t = single_costs[0][1]

            # Enhanced two-step lookahead when remaining small
            if 1 < len(remaining) <= 10:
                topk = single_costs[:3]  # consider top-3 candidates
                pair_best_cost = None
                pair_best_t = None
                for c1, t in topk:
                    best_next_after_t = None
                    for u in remaining:
                        if u == t:
                            continue
                        cu = evaluate(seq + [t, u])
                        if best_next_after_t is None or cu < best_next_after_t:
                            best_next_after_t = cu
                    score = best_next_after_t if best_next_after_t is not None else c1
                    if pair_best_cost is None or score < pair_best_cost:
                        pair_best_cost = score
                        pair_best_t = t
                if pair_best_t is not None:
                    best_t = pair_best_t

            seq.append(best_t)
            remaining.remove(best_t)

        total_cost = evaluate(seq)
        return total_cost, seq

    def beam_sequence(start=None, beam_width=2, prefix_limit=6):
        # Limited-width beam search to explore better prefixes, then complete greedily.
        if start is None:
            starts = [random.randint(0, n - 1)]
        else:
            starts = [start]

        beam = []
        for s in starts:
            rem = [i for i in range(n) if i != s]
            seq = [s]
            c = evaluate(seq)
            beam.append((c, seq, rem))

        steps = 1
        max_prefix = min(prefix_limit, n)
        while steps < max_prefix and beam:
            new_beam = []
            for c, seq, rem in beam:
                # Expand with top single-step candidates
                single = [(evaluate(seq + [t]), t) for t in rem]
                single.sort()
                m = min(4 if n <= 15 else 3, len(single))
                for k in range(m):
                    ct, t = single[k]
                    new_seq = seq + [t]
                    new_rem = [x for x in rem if x != t]
                    new_beam.append((ct, new_seq, new_rem))
            new_beam.sort(key=lambda x: x[0])
            beam = new_beam[:beam_width]
            steps += 1

        # Complete each beam candidate greedily and pick best
        best_cost = None
        best_seq_full = None
        for c, seq, rem in beam:
            seq2 = list(seq)
            remaining = list(rem)
            while remaining:
                single_costs = [(evaluate(seq2 + [t]), t) for t in remaining]
                single_costs.sort()
                if 1 < len(remaining) <= 10:
                    topk = single_costs[:3]
                    pair_best = None
                    pair_t = None
                    for c1, t in topk:
                        best_next = None
                        for u in remaining:
                            if u == t:
                                continue
                            cu = evaluate(seq2 + [t, u])
                            if best_next is None or cu < best_next:
                                best_next = cu
                        score = best_next if best_next is not None else c1
                        if pair_best is None or score < pair_best:
                            pair_best = score
                            pair_t = t
                    next_t = pair_t
                else:
                    next_t = single_costs[0][1]
                seq2.append(next_t)
                remaining.remove(next_t)
            c_full = evaluate(seq2)
            if best_cost is None or c_full < best_cost:
                best_cost = c_full
                best_seq_full = seq2

        return best_cost, best_seq_full

    def local_improve(seq, max_passes=2):
        # Hill-climb using adjacent swaps, limited reinsertion, block moves, and small 2-opt
        best_seq = list(seq)
        best_cost = evaluate(best_seq)
        length = len(best_seq)

        passes = 0
        improved = True
        while improved and passes < max_passes:
            improved = False
            passes += 1

            # Adjacent swap improvement pass (first-improvement)
            i = 0
            while i < length - 1:
                cand = best_seq[:]
                cand[i], cand[i + 1] = cand[i + 1], cand[i]
                c = evaluate(cand)
                if c < best_cost:
                    best_seq = cand
                    best_cost = c
                    improved = True
                    # do not advance i to allow cascading improvements
                else:
                    i += 1

            # Limited reinsertion (small window) to escape local minima
            window = 2 if length > 20 else 3
            made_move = False
            for i in range(length):
                for delta in range(-window, window + 1):
                    j = i + delta
                    if j < 0 or j >= length or j == i:
                        continue
                    cand = best_seq[:]
                    x = cand.pop(i)
                    cand.insert(j, x)
                    c = evaluate(cand)
                    if c < best_cost:
                        best_seq = cand
                        best_cost = c
                        improved = True
                        made_move = True
                        break
                if made_move:
                    break

            # Block move: move a short contiguous segment to a nearby or extreme position
            if not improved and length >= 4:
                seg_limit = 2 if length <= 28 else 1  # try seg_len 2 (and 3 on small n)
                moved = False
                for seg_len in range(2, 2 + seg_limit):
                    stride = max(1, length // 18)
                    for i in range(0, length - seg_len + 1, stride):
                        block = best_seq[i:i + seg_len]
                        rest = best_seq[:i] + best_seq[i + seg_len:]
                        # candidate insertion positions: band around i and extremes
                        band = 4 if length > 20 else 5
                        cand_positions = set([0, len(rest)])
                        for delta in range(-band, band + 1):
                            j = i + delta
                            if 0 <= j <= len(rest):
                                cand_positions.add(j)
                        for j in cand_positions:
                            cand = rest[:j] + block + rest[j:]
                            c = evaluate(cand)
                            if c < best_cost:
                                best_seq = cand
                                best_cost = c
                                improved = True
                                moved = True
                                break
                        if moved:
                            break
                    if moved:
                        break

            # Limited non-adjacent 2-opt (swap distant positions within a short band)
            if not improved:
                made_move = False
                for i in range(0, length - 2):
                    upper = min(i + 9, length - 1)
                    for j in range(i + 2, upper + 1):
                        cand = best_seq[:]
                        cand[i], cand[j] = cand[j], cand[i]
                        c = evaluate(cand)
                        if c < best_cost:
                            best_seq = cand
                            best_cost = c
                            improved = True
                            made_move = True
                            break
                    if made_move:
                        break

            # Global reinsertion sampling: move a few sampled txns to coarse positions
            if not improved and length >= 8:
                sample = min(6, length)
                idxs = sorted(random.sample(range(length), sample))
                made_move = False
                for i in idxs:
                    base = best_seq[:]
                    x = base.pop(i)
                    rest = base
                    # coarse grid + extremes
                    cand_positions = {0, len(rest)}
                    step = max(1, length // 12)
                    for j in range(0, len(rest) + 1, step):
                        cand_positions.add(j)
                    for j in cand_positions:
                        cand = rest[:j] + [x] + rest[j:]
                        c = evaluate(cand)
                        if c < best_cost:
                            best_seq = cand
                            best_cost = c
                            improved = True
                            made_move = True
                            break
                    if made_move:
                        break

        return best_cost, best_seq

    def lns_improve(seq, attempts=2):
        """
        Large Neighborhood Search: destroy-and-repair.
        Remove a small set of transactions and greedily reinsert them to minimize makespan.
        """
        best_seq = list(seq)
        best_cost = evaluate(best_seq)

        # neighborhood size based on problem scale
        if n <= 15:
            k = 3
        elif n <= 40:
            k = 4
        elif n <= 80:
            k = 5
        else:
            k = 6

        attempts = max(int(attempts), 1)

        for _ in range(attempts):
            if len(best_seq) <= k:
                break

            # choose k positions to remove
            remove_idx = sorted(random.sample(range(len(best_seq)), k))
            removed = [best_seq[i] for i in remove_idx]
            removed_set = set(removed)

            remaining_seq = [x for x in best_seq if x not in removed_set]
            rebuilt = list(remaining_seq)

            # reinsert removed txns one by one near their original positions
            for r_idx, t in enumerate(removed):
                pos0 = min(len(rebuilt), max(0, remove_idx[r_idx]))
                # consider positions in a small band around pos0 plus ends
                band = 3 if len(rebuilt) > 20 else 4
                cand_positions = set()
                for delta in range(-band, band + 1):
                    j = pos0 + delta
                    if 0 <= j <= len(rebuilt):
                        cand_positions.add(j)
                cand_positions.add(0)
                cand_positions.add(len(rebuilt))

                best_ins_cost = None
                best_ins_seq = None

                for j in cand_positions:
                    cand_seq = rebuilt[:j] + [t] + rebuilt[j:]
                    c = evaluate(cand_seq)
                    if best_ins_cost is None or c < best_ins_cost:
                        best_ins_cost = c
                        best_ins_seq = cand_seq

                if best_ins_seq is not None:
                    rebuilt = best_ins_seq

            c_new = evaluate(rebuilt)
            if c_new < best_cost:
                best_cost = c_new
                best_seq = rebuilt
                # quick polish
                polish_cost, polish_seq = local_improve(best_seq, max_passes=1)
                if polish_cost < best_cost:
                    best_cost, best_seq = polish_cost, polish_seq

        return best_cost, best_seq

    def path_relink(source_seq, target_seq, max_steps=20):
        """
        Path relinking: move source sequence toward target sequence by inserting elements
        to match the target's prefix. Keeps the best encountered solution.
        """
        current = list(source_seq)
        best_seq = list(current)
        best_cost = evaluate(current)

        steps = 0
        nloc = len(current)

        for i in range(min(nloc, max_steps)):
            if i >= nloc:
                break
            if current[i] == target_seq[i]:
                continue

            try:
                j = current.index(target_seq[i])
            except ValueError:
                continue

            cand = current[:]
            x = cand.pop(j)
            cand.insert(i, x)
            c = evaluate(cand)

            # accept improving or periodic non-improving move to ensure progress
            if c <= best_cost or (steps % 3 == 0):
                current = cand
                steps += 1
                if c < best_cost:
                    best_cost = c
                    best_seq = cand
            else:
                steps += 1

        return best_cost, best_seq

    # Multi-start strategy: try multiple diverse starts and keep the best
    restarts = min(max(4, int(num_seqs) if num_seqs is not None else 6), 7)
    start_set = set()

    # Include a few heuristic starts for diversity
    if n > 0:
        start_set.add(0)
        start_set.add(random.randint(0, n - 1))
        # Best single-txn by standalone cost (cheap proxy)
        best_start_t = None
        best_single_cost = None
        sample_n = min(n, 10)
        for t in range(sample_n):
            c = evaluate([t])
            if best_single_cost is None or c < best_single_cost:
                best_single_cost = c
                best_start_t = t
        if best_start_t is not None:
            start_set.add(best_start_t)

        # Best pair-prefix start among a small sample (choose t from best pair [t,u])
        pair_best_t = None
        pair_best_cost = None
        for t in range(sample_n):
            for u in range(sample_n):
                if u == t:
                    continue
                c = evaluate([t, u])
                if pair_best_cost is None or c < pair_best_cost:
                    pair_best_cost = c
                    pair_best_t = t
        if pair_best_t is not None:
            start_set.add(pair_best_t)

    # Fill with random starts up to restart budget
    while len(start_set) < min(restarts, n):
        start_set.add(random.randint(0, n - 1))

    best_overall_cost = None
    best_overall_seq = None
    candidates = []

    for s in start_set:
        # Use limited beam search for moderate sizes; fallback to greedy for larger n
        if n <= 40:
            bw = 4 if n <= 15 else (3 if n <= 18 else 2)
            plim = 10 if n <= 15 else (8 if n <= 20 else 6)
            construct_cost, construct_seq = beam_sequence(start=s, beam_width=bw, prefix_limit=plim)
        else:
            construct_cost, construct_seq = greedy_sequence(start=s)

        improved_cost, improved_seq = local_improve(
            construct_seq,
            max_passes=(3 if n > 25 else 4)
        )

        # Large Neighborhood Search (destroy-repair) for diversification and escape
        lns_attempts = 2 if n <= 25 else (3 if n <= 60 else 2)
        lns_cost, lns_seq = lns_improve(improved_seq, attempts=lns_attempts)

        # Light polish after LNS if beneficial
        if lns_cost < improved_cost:
            final_cost, final_seq = local_improve(lns_seq, max_passes=1)
            if final_cost >= lns_cost:
                final_cost, final_seq = lns_cost, lns_seq
        else:
            final_cost, final_seq = improved_cost, improved_seq

        candidates.append((final_cost, final_seq))

        if best_overall_cost is None or final_cost < best_overall_cost:
            best_overall_cost = final_cost
            best_overall_seq = final_seq

    # Add a pairwise-preference ranked seed as an additional candidate
    ranked_seq = build_ranked_sequence()
    if ranked_seq is not None and len(ranked_seq) == n:
        r_cost = evaluate(ranked_seq)
        r_im_cost, r_im_seq = local_improve(ranked_seq, max_passes=(3 if n > 25 else 4))
        # LNS to diversify around the ranked seed
        lns_attempts = 2 if n <= 25 else (3 if n <= 60 else 2)
        r_lns_cost, r_lns_seq = lns_improve(r_im_seq, attempts=lns_attempts)
        if r_lns_cost < r_im_cost:
            r_final_cost, r_final_seq = local_improve(r_lns_seq, max_passes=1)
            if r_final_cost >= r_lns_cost:
                r_final_cost, r_final_seq = r_lns_cost, r_lns_seq
        else:
            r_final_cost, r_final_seq = r_im_cost, r_im_seq

        candidates.append((r_final_cost, r_final_seq))
        if best_overall_cost is None or r_final_cost < best_overall_cost:
            best_overall_cost, best_overall_seq = r_final_cost, r_final_seq

    # Optional path relinking between top candidates for small/medium n
    if len(candidates) >= 2 and n <= 28:
        candidates.sort(key=lambda x: x[0])
        base_cost, base_seq = candidates[0]
        guide_cost, guide_seq = candidates[1]
        pr_cost, pr_seq = path_relink(base_seq, guide_seq, max_steps=min(20, n))
        if pr_cost < best_overall_cost:
            # final small polish
            pr_polish_cost, pr_polish_seq = local_improve(pr_seq, max_passes=1)
            if pr_polish_cost < pr_cost:
                best_overall_cost, best_overall_seq = pr_polish_cost, pr_polish_seq
            else:
                best_overall_cost, best_overall_seq = pr_cost, pr_seq

    # Safety checks
    assert best_overall_seq is not None
    assert len(best_overall_seq) == n
    assert len(set(best_overall_seq)) == n

    return best_overall_cost, best_overall_seq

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
