# EVOLVE-BLOCK-START

import time
import random
import numpy as np

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Find a near-optimal schedule that minimizes makespan.

    Strategy improvements:
    - Beam search on the first few positions to escape early greedy traps
    - Greedy completion with limited two-step lookahead and caching
    - Stronger local improvement: adjacent swaps + insertion (re-insert) moves
    - Smarter multi-start: mix best-first starts and random starts
    - Memoize prefix-cost evaluations across the whole search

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

    def greedy_complete_with_lookahead(prefix_seq, prefix_remaining):
        # Complete a schedule starting from a given prefix using greedy + light lookahead
        seq = list(prefix_seq)
        remaining = list(prefix_remaining)

        k_beam = 3
        lookahead_steps = min(5, max(1, num_txns // 4))

        steps_done = len(seq)
        for step in range(len(remaining)):
            # Evaluate one-step costs for all candidates
            one_step_scores = []
            for t in remaining:
                c1 = seq_cost(seq + [t])
                one_step_scores.append((c1, t))
            one_step_scores.sort(key=lambda x: x[0])
            candidates = one_step_scores[:min(k_beam, len(one_step_scores))]

            # For early part of completion, add a two-step tie-break
            if (steps_done + step) < lookahead_steps + len(prefix_seq) and len(remaining) >= 2:
                best_t = None
                best_score = (float("inf"), float("inf"))  # (one_step, best_two_step)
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
                best_t = candidates[0][1]

            seq.append(best_t)
            remaining.remove(best_t)

        return seq_cost(seq), seq

    def beam_prefix_search(start_txn):
        # Run a narrow beam search on the first few positions, then greedy-complete
        if num_txns == 1:
            return seq_cost([start_txn]), [start_txn]

        beam_width = 3
        # Depth for beam prefix; small to control runtime
        beam_depth = min(6, max(2, num_txns // 5))
        # Limit per-state branching to keep the frontier small
        per_state_branch = 3

        # Initialize beam with the starting txn
        rem0 = [i for i in range(num_txns) if i != start_txn]
        beam = [(seq_cost([start_txn]), [start_txn], rem0)]
        seen = {tuple([start_txn])}

        depth = 1
        while depth < min(beam_depth, num_txns):
            expansions = []
            for c, seq, remaining in beam:
                # Expand current state by trying top-k promising next txns
                scores = []
                for t in remaining:
                    c1 = seq_cost(seq + [t])
                    scores.append((c1, t))
                scores.sort(key=lambda x: x[0])
                for c1, t in scores[:min(per_state_branch, len(scores))]:
                    new_seq = seq + [t]
                    key = tuple(new_seq)
                    if key in seen:
                        continue
                    seen.add(key)
                    new_remaining = [x for x in remaining if x != t]
                    expansions.append((c1, new_seq, new_remaining))
            if not expansions:
                break
            # Keep the best few partial sequences
            expansions.sort(key=lambda x: x[0])
            beam = expansions[:min(beam_width, len(expansions))]
            depth += 1

        # Pick the best partial and greedy-complete it
        beam.sort(key=lambda x: x[0])
        best_c, best_prefix, best_remaining = beam[0]
        return greedy_complete_with_lookahead(best_prefix, best_remaining)

    def local_adjacent_swaps(seq, max_passes=2):
        # Improve schedule by swapping adjacent txns when it reduces makespan
        best_seq = list(seq)
        best_cost = seq_cost(best_seq)
        for _ in range(max_passes):
            improved = False
            i = 0
            while i < len(best_seq) - 1:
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
        return best_cost, best_seq

    def local_reinsert(seq, max_passes=2, window=8):
        # Try moving a txn to a different position (bounded window) to reduce cost
        n = len(seq)
        best_seq = list(seq)
        best_cost = seq_cost(best_seq)
        if n <= 2:
            return best_cost, best_seq

        for _ in range(max_passes):
            improved = False
            for i in range(n):
                txn = best_seq[i]
                # Choose target range around current position to control runtime
                start_j = max(0, i - window)
                end_j = min(n - 1, i + window)
                for j in range(start_j, end_j + 1):
                    if j == i:
                        continue
                    cand = best_seq[:]
                    # Remove at i and insert before index j (adjust if after removal)
                    moved = cand.pop(i)
                    insert_at = j if j < i else j
                    cand.insert(insert_at, moved)
                    c = seq_cost(cand)
                    if c < best_cost:
                        best_cost = c
                        best_seq = cand
                        improved = True
                        # Restart scan after improvement
                        break
                if improved:
                    break
            if not improved:
                break
        return best_cost, best_seq

    def multi_start_search():
        # Helper: small stochastic local search with simulated annealing to escape local minima
        def local_anneal(seq, iters=200, start_temp=0.05, end_temp=0.001):
            n = len(seq)
            if n <= 1:
                return seq_cost(seq), list(seq)
            cur_seq = list(seq)
            cur_cost = seq_cost(cur_seq)
            best_seq = list(cur_seq)
            best_cost = cur_cost

            # Scale temperature with problem size and cost magnitude
            if start_temp <= 0:
                start_temp = 0.05
            T0 = start_temp * max(1.0, cur_cost / 1000.0)
            T1 = end_temp * max(1.0, cur_cost / 1000.0)

            for it in range(max(1, iters)):
                # Geometric cooling
                alpha = it / max(1, iters - 1)
                T = T0 * (T1 / max(1e-12, T0)) ** alpha

                # Propose a small local move
                if n >= 2 and random.random() < 0.5:
                    i = random.randrange(0, n - 1)
                    cand = cur_seq[:]
                    cand[i], cand[i + 1] = cand[i + 1], cand[i]
                else:
                    i = random.randrange(0, n)
                    j = random.randrange(0, n - 1)
                    if j >= i:
                        j += 1
                    cand = cur_seq[:]
                    moved = cand.pop(i)
                    cand.insert(j, moved)

                c = seq_cost(cand)
                delta = c - cur_cost
                if delta < 0 or random.random() < (0.0 if T <= 0 else np.exp(-delta / max(1e-12, T))):
                    cur_seq = cand
                    cur_cost = c
                    if c < best_cost:
                        best_cost = c
                        best_seq = cand

            return best_cost, best_seq

        # Helper: build pairwise margin matrix and Borda-style scores
        def build_pairwise_preferences(n, sample_limit=None):
            M = np.zeros((n, n), dtype=float)
            pairs = []
            if sample_limit is None:
                for i in range(n):
                    for j in range(i + 1, n):
                        pairs.append((i, j))
            else:
                all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
                rnd = random.Random(1337)  # deterministic sampling
                rnd.shuffle(all_pairs)
                pairs = all_pairs[:sample_limit]

            for (i, j) in pairs:
                c_ij = seq_cost([i, j])
                c_ji = seq_cost([j, i])
                m = c_ji - c_ij  # positive => i preferred before j
                M[i, j] = m
                M[j, i] = -m
            # Borda net margin (row sums)
            scores = M.sum(axis=1)
            # Copeland-style tie-break: wins-losses
            wins = (M > 0).sum(axis=1)
            losses = (M < 0).sum(axis=1)
            copeland = wins - losses
            return M, scores, copeland

        best_overall_cost = float("inf")
        best_overall_seq = None

        all_txns = list(range(num_txns))

        # 1) Pairwise preference ranking to get strong global initial permutations
        if num_txns <= 60:
            sample_limit = None
        else:
            # Limit pairwise evaluations for large n
            max_pairs = min((num_txns * (num_txns - 1)) // 2, 5000)
            sample_limit = max_pairs

        M, borda_scores, copeland = build_pairwise_preferences(num_txns, sample_limit=sample_limit)

        # Initial ordering via Borda (using numpy.argsort for primary order)
        primary_order = list(np.argsort(-borda_scores, kind="mergesort"))
        # Deterministic tie-breaking with Copeland score and txn id
        borda_order = sorted(primary_order, key=lambda i: (-borda_scores[i], -copeland[i], i))
        candidates = [borda_order, list(reversed(borda_order))]

        # Optional spectral ranking for small n (<=40): principal eigenvector of M M^T
        if num_txns <= 40:
            try:
                S = M @ M.T
                vals, vecs = np.linalg.eigh(S)
                v = vecs[:, -1].real
                spec_order = list(np.argsort(-v, kind="mergesort"))
                # Add spectral candidates
                candidates.append(spec_order)
                candidates.append(list(reversed(spec_order)))
            except Exception:
                pass

        # 2) Existing beam+greedy starts for diversity
        # Score each txn as a potential start using prefix cost
        start_scores = [(seq_cost([t]), t) for t in all_txns]
        start_scores.sort(key=lambda x: (x[0], x[1]))
        k_best = min(max(1, num_seqs // 2), num_txns)
        best_starts = [t for _, t in start_scores[:k_best]]

        # Add random diversity
        random_starts = all_txns[:]
        random.shuffle(random_starts)
        random_starts = [t for t in random_starts if t not in best_starts]
        random_starts = random_starts[:max(0, num_seqs - len(best_starts))]

        starts = best_starts + random_starts
        if num_seqs >= num_txns:
            starts = all_txns

        # Build schedules from starts using beam prefix search
        for s in starts:
            c_g, seq_g = beam_prefix_search(s)
            candidates.append(seq_g)

        # Deduplicate candidates by tuple
        uniq = []
        seen = set()
        for seq in candidates:
            tup = tuple(seq)
            if tup not in seen and len(seq) == num_txns:
                seen.add(tup)
                uniq.append(seq)

        # 3) Refine each candidate with local improvements + light annealing; keep the best
        for seq in uniq:
            # Ensure it's a valid permutation
            if sorted(seq) != all_txns:
                continue

            # Local improvements
            c0 = seq_cost(seq)
            c_a, seq_a = local_adjacent_swaps(seq, max_passes=2)
            c_l, seq_l = local_reinsert(seq_a, max_passes=2, window=max(4, num_txns // 10))
            # Light annealing to escape local minima
            iters = min(200, max(50, 5 * num_txns))
            c_s, seq_s = local_anneal(seq_l, iters=iters, start_temp=0.02, end_temp=0.001)
            # Final polish
            c_f, seq_f = local_adjacent_swaps(seq_s, max_passes=1)
            c_f2, seq_f2 = local_reinsert(seq_f, max_passes=1, window=max(3, num_txns // 20))

            final_cost = c_f2
            final_seq = seq_f2
            if final_cost < best_overall_cost:
                best_overall_cost = final_cost
                best_overall_seq = final_seq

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
