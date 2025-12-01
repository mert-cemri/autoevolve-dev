# EVOLVE-BLOCK-START

import time
import random
import numpy as np
import math

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Find a near-optimal schedule that minimizes makespan.

    Key upgrades:
    - Narrow beam search to build stronger prefixes before greedy completion
    - Pairwise preference ranking (Borda/Copeland) to generate global candidates
    - Local improvement via adjacent swaps + bounded reinsertion
    - Light simulated annealing to escape local minima
    - Global memoization of prefix costs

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
        c = workload.get_opt_seq_cost(list(seq))
        cost_cache[key] = c
        return c

    def greedy_complete_with_lookahead(prefix_seq, prefix_remaining):
        # Complete a schedule starting from a given prefix using greedy + light lookahead
        seq = list(prefix_seq)
        remaining = list(prefix_remaining)

        k_beam = 3
        lookahead_steps = min(6, max(2, num_txns // 4))

        steps_done = len(seq)
        for step in range(len(remaining)):
            # Evaluate one-step costs for all candidates
            one_step_scores = []
            for t in remaining:
                c1 = seq_cost(seq + [t])
                one_step_scores.append((c1, t))
            one_step_scores.sort(key=lambda x: x[0])
            candidates = one_step_scores[:min(k_beam, len(one_step_scores))]

            # Early two-step tie-break to better anticipate conflicts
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
        # Narrow beam search over first few positions, then greedy-complete
        if num_txns == 1:
            return seq_cost([start_txn]), [start_txn]

        beam_width = 3
        beam_depth = min(6, max(2, num_txns // 5))
        per_state_branch = 3

        rem0 = [i for i in range(num_txns) if i != start_txn]
        beam = [(seq_cost([start_txn]), [start_txn], rem0)]
        seen = {tuple([start_txn])}

        depth = 1
        while depth < min(beam_depth, num_txns):
            expansions = []
            for c, seq, remaining in beam:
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
            expansions.sort(key=lambda x: x[0])
            beam = expansions[:min(beam_width, len(expansions))]
            depth += 1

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
                start_j = max(0, i - window)
                end_j = min(n - 1, i + window)
                for j in range(start_j, end_j + 1):
                    if j == i:
                        continue
                    cand = best_seq[:]
                    moved = cand.pop(i)
                    ins_j = j
                    if j > i:
                        ins_j = j - 1
                    cand.insert(ins_j, moved)
                    c = seq_cost(cand)
                    if c < best_cost:
                        best_cost = c
                        best_seq = cand
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return best_cost, best_seq

    def local_anneal(seq, iters=200, start_temp=0.02, end_temp=0.001):
        # Simulated annealing over permutations with swap/insert proposals
        n = len(seq)
        if n <= 1:
            return seq_cost(seq), list(seq)

        cur_seq = list(seq)
        cur_cost = seq_cost(cur_seq)
        best_seq = list(cur_seq)
        best_cost = cur_cost

        T0 = max(1e-9, start_temp * max(1.0, cur_cost / 1000.0))
        T1 = max(1e-12, end_temp * max(1.0, cur_cost / 1000.0))

        for it in range(max(1, iters)):
            alpha = it / max(1, iters - 1)
            T = T0 * (T1 / T0) ** alpha

            if random.random() < 0.5 and n >= 2:
                # Adjacent or random swap
                if random.random() < 0.6:
                    i = random.randrange(0, n - 1)
                    j = i + 1
                else:
                    i, j = sorted(random.sample(range(n), 2))
                cand = cur_seq[:]
                cand[i], cand[j] = cand[j], cand[i]
            else:
                # Random reinsertion
                i = random.randrange(0, n)
                j = random.randrange(0, n - 1)
                if j >= i:
                    j += 1
                cand = cur_seq[:]
                x = cand.pop(i)
                cand.insert(j, x)

            c = seq_cost(cand)
            delta = c - cur_cost
            if delta < 0 or random.random() < (0.0 if T <= 0 else math.exp(-delta / max(1e-12, T))):
                cur_seq = cand
                cur_cost = c
                if c < best_cost:
                    best_cost = c
                    best_seq = cand

        return best_cost, best_seq

    def build_pairwise_preferences(n, sample_limit=None):
        # Pairwise margin matrix M[i,j] = (cost[j,i] - cost[i,j])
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

        scores = M.sum(axis=1)  # Borda net margins
        wins = (M > 0).sum(axis=1)
        losses = (M < 0).sum(axis=1)
        copeland = wins - losses
        return M, scores, copeland

    def rank_centrality_order(M):
        """
        Rank-Centrality / Spectral ordering from pairwise margins using a
        smooth logistic transform to probabilities and Markov chain stationary distribution.

        Steps:
        - P_ij = sigmoid(beta * M_ij), P_ii = 0
        - Row-normalize to T (transition matrix)
        - Compute principal left eigenvector of T (eigenvector of T^T with eigenvalue ~1)
        - Sort by descending stationary probability
        """
        n = M.shape[0]
        if n == 0:
            return [], np.array([])
        # Determine a scale for margins to avoid sigmoid saturation
        triu_idx = np.triu_indices(n, 1)
        abs_margins = np.abs(M[triu_idx])
        if abs_margins.size == 0 or not np.any(abs_margins > 0):
            order = list(range(n))
            v = np.ones(n) / max(1, n)
            return order, v
        scale = float(np.median(abs_margins[abs_margins > 0])) if np.any(abs_margins > 0) else 1.0
        # Tune beta by problem size; smaller beta for larger n
        beta_base = 0.05 if n <= 60 else 0.02
        beta = beta_base / max(1.0, scale)
        # Logistic transform to probabilities; add tiny epsilon smoothing
        eps = 1e-8
        P = 1.0 / (1.0 + np.exp(-beta * M))
        np.fill_diagonal(P, 0.0)
        T = P + eps
        row_sums = T.sum(axis=1, keepdims=True)
        # Avoid division by zero; if a row is all zeros, make it uniform
        zero_rows = (row_sums[:, 0] == 0)
        if np.any(zero_rows):
            T[zero_rows, :] = 1.0 / n
            row_sums = T.sum(axis=1, keepdims=True)
        T = T / row_sums

        # Compute stationary distribution as principal left eigenvector
        try:
            vals, vecs = np.linalg.eig(T.T)
            # Pick eigenvector with eigenvalue closest to 1 by real part
            idx = int(np.argmax(np.real(vals)))
            v = np.real(vecs[:, idx])
        except Exception:
            # Fallback: simple power iteration on T^T
            v = np.ones(n) / n
            for _ in range(200):
                v = T.T @ v
            v = np.real(v)

        # Ensure non-negative and normalized
        v = np.maximum(v, 0.0)
        if float(v.sum()) <= 0:
            v = np.ones(n)
        v = v / v.sum()
        order = list(np.argsort(-v, kind="mergesort"))
        return order, v

    def multi_start_search():
        best_overall_cost = float("inf")
        best_overall_seq = None
        all_txns = list(range(num_txns))

        # 1) Pairwise global ranking to seed strong candidates
        if num_txns <= 60:
            sample_limit = None
        else:
            sample_limit = min((num_txns * (num_txns - 1)) // 2, 5000)

        M, borda_scores, copeland = build_pairwise_preferences(num_txns, sample_limit=sample_limit)
        primary_order = list(np.argsort(-borda_scores, kind="mergesort"))
        borda_order = sorted(primary_order, key=lambda i: (-borda_scores[i], -copeland[i], i))

        candidates = []
        order_spectral = None
        v_stationary = None
        # Rank-Centrality spectral ordering as a global signal
        try:
            order_spectral, v_stationary = rank_centrality_order(M)
        except Exception:
            order_spectral, v_stationary = None, None

        if len(borda_order) == num_txns:
            candidates.append(borda_order)
            candidates.append(list(reversed(borda_order)))
        if order_spectral is not None and len(order_spectral) == num_txns:
            candidates.append(order_spectral)
            candidates.append(list(reversed(order_spectral)))

        # 2) Beam-prefix search from promising single starts
        start_scores = [(seq_cost([t]), t) for t in all_txns]
        start_scores.sort(key=lambda x: (x[0], x[1]))
        k_best = min(max(1, num_seqs // 2), num_txns)
        best_starts = [t for _, t in start_scores[:k_best]]

        # Add spectral top starts if available
        spectral_starts = []
        if 'order_spectral' in locals() and order_spectral is not None:
            k_spec = min(max(1, k_best), num_txns)
            spectral_starts = order_spectral[:k_spec]

        # Add random diversity starts
        base_starts = list(dict.fromkeys(best_starts + spectral_starts))  # dedup, keep order
        rnd_pool = [t for t in all_txns if t not in base_starts]
        random.shuffle(rnd_pool)
        need = max(0, (num_seqs if isinstance(num_seqs, int) else k_best) - len(base_starts))
        rnd_starts = rnd_pool[:need]
        starts = base_starts + rnd_starts
        if isinstance(num_seqs, int) and num_seqs >= num_txns:
            starts = all_txns

        for s in starts:
            c_g, seq_g = beam_prefix_search(s)
            candidates.append(seq_g)

        # Deduplicate candidates
        uniq = []
        seen = set()
        for seq in candidates:
            tup = tuple(seq)
            if tup not in seen and len(seq) == num_txns:
                seen.add(tup)
                uniq.append(seq)

        # 3) Refine each candidate with local moves + light annealing
        for seq in uniq:
            if sorted(seq) != all_txns:
                continue
            c0 = seq_cost(seq)
            c_a, seq_a = local_adjacent_swaps(seq, max_passes=2)
            c_l, seq_l = local_reinsert(seq_a, max_passes=2, window=max(4, num_txns // 10))
            iters = min(250, max(60, 6 * num_txns))
            c_s, seq_s = local_anneal(seq_l, iters=iters, start_temp=0.02, end_temp=0.001)
            c_f, seq_f = local_adjacent_swaps(seq_s, max_passes=1)
            c_f2, seq_f2 = local_reinsert(seq_f, max_passes=1, window=max(3, num_txns // 20))

            final_cost = c_f2
            final_seq = seq_f2
            if final_cost < best_overall_cost:
                best_overall_cost = final_cost
                best_overall_seq = final_seq

        # Fallback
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
