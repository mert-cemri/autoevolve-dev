# EVOLVE-BLOCK-START

import time
import random
import numpy as np

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Enhanced schedule search:
    - Deterministic greedy-informed beam initialization (choose best starters by marginal cost).
    - At each beam expansion, evaluate all remaining candidates and keep top-k by true incremental cost
      instead of random sampling.
    - Final solution refinement via lightweight local search (adjacent swaps + random insertions).

    Returns:
        Tuple of (lowest makespan, corresponding schedule)
    """
    n = workload.num_txns
    if n <= 1:
        seq = list(range(n))
        return workload.get_opt_seq_cost(seq), seq

    # Beam parameters scale with problem size and keep runtime bounded
    beam_width = min(max(4, n // 3), 10)
    init_width = min(beam_width, n)
    candidate_sample_k = max(6, min(16, max(6, n // 2)))  # bound the branching factor

    use_incremental = hasattr(workload, "get_incremental_seq_cost")

    def eval_extend(seq, key_map, cost, t):
        """
        Extend a partial schedule by transaction t and return the new cost and key_map.
        Uses incremental evaluation if available; otherwise falls back to full cost.
        """
        if use_incremental:
            km_copy = key_map.copy() if key_map is not None else {}
            new_km, new_cost = workload.get_incremental_seq_cost(t, km_copy, cost)
            return new_cost, new_km
        else:
            new_seq = seq + [t]
            return workload.get_opt_seq_cost(new_seq), None

    def run_beam_search():
        # Initialize beam with the best starting transactions by marginal cost (plus a dash of randomness)
        all_txns = list(range(n))
        init_candidates = []
        for t in all_txns:
            if use_incremental:
                km, c = workload.get_incremental_seq_cost(t, {}, 0)
            else:
                km, c = None, workload.get_opt_seq_cost([t])
            init_candidates.append((c, [t], km))
        init_candidates.sort(key=lambda x: x[0])

        # Keep half best deterministic starters and half randomized from the rest for diversity
        take_det = max(1, init_width // 2)
        deterministic_starts = init_candidates[:take_det]
        remaining_starts = init_candidates[take_det:]
        random.shuffle(remaining_starts)
        beam = deterministic_starts + remaining_starts[: max(0, init_width - take_det)]

        # Expand beam n-1 times to reach full sequences
        for _ in range(n - 1):
            new_beam = []
            for c, seq, km in beam:
                used = set(seq)
                remaining = [x for x in all_txns if x not in used]
                if not remaining:
                    new_beam.append((c, seq, km))
                    continue

                # Evaluate all remaining candidates and pick the best ones by incremental cost
                evaluated = []
                for t in remaining:
                    new_cost, new_km = eval_extend(seq, km, c, t)
                    evaluated.append((new_cost, t, new_km))
                evaluated.sort(key=lambda x: x[0])

                for new_cost, t, new_km in evaluated[:candidate_sample_k]:
                    new_beam.append((new_cost, seq + [t], new_km))

            if not new_beam:
                break

            # Keep the best states with diversity by last transaction chosen
            new_beam.sort(key=lambda x: x[0])

            pruned = []
            used_last = set()
            for item in new_beam:
                last = item[1][-1]
                if last not in used_last:
                    pruned.append(item)
                    used_last.add(last)
                if len(pruned) >= beam_width:
                    break

            # If not enough diversity (many states share last), fill remaining slots by best cost
            if len(pruned) < beam_width:
                for item in new_beam:
                    if item in pruned:
                        continue
                    pruned.append(item)
                    if len(pruned) >= beam_width:
                        break
            beam = pruned

        # Choose best complete sequence
        best_c, best_seq, _ = min(beam, key=lambda x: x[0])
        # Recompute exact cost to ensure consistency
        final_cost = workload.get_opt_seq_cost(best_seq)
        return final_cost, best_seq

    # Lightweight local search to polish the schedule
    def improve_by_insertions(seq, initial_cost, max_iters=150):
        best_seq = seq[:]
        best_cost = initial_cost
        n_local = len(seq)
        tried = 0
        no_improve_rounds = 0
        visited = set()
        # Explore a sampled set of insertion moves per round
        while tried < max_iters and no_improve_rounds < 3:
            improved = False
            moves = set()
            # Sample O(n) distinct moves per round
            samples = max(3 * n_local, 60)
            for _ in range(samples):
                i = random.randrange(n_local)
                j = random.randrange(n_local)
                if i == j:
                    continue
                moves.add((i, j))
            for i, j in moves:
                cand = best_seq[:]
                x = cand.pop(i)
                cand.insert(j, x)
                key = tuple(cand)
                if key in visited:
                    continue
                visited.add(key)
                cost = workload.get_opt_seq_cost(cand)
                tried += 1
                if cost < best_cost:
                    best_cost = cost
                    best_seq = cand
                    improved = True
                    break
            if not improved:
                no_improve_rounds += 1
        return best_seq, best_cost

    # Multi-start to escape local minima; num_seqs controls restarts
    restarts = max(5, int(num_seqs)) if num_seqs is not None else 5
    best_overall_cost = float("inf")
    best_overall_seq = None
    for _ in range(restarts):
        cost, seq = run_beam_search()
        if cost < best_overall_cost:
            best_overall_cost = cost
            best_overall_seq = seq

    # Breakthrough: Pairwise weighted linear ordering optimized via vectorized local search (einsum)
    # Build pairwise weight matrix W where W[i,j] > 0 means i before j is preferred.
    def build_pairwise_W(n, max_pairs_large=20000):
        # W is antisymmetric: W[j,i] = -W[i,j]; diagonal = 0
        W = np.zeros((n, n), dtype=np.float64)
        if n <= 70:
            # Full pairwise evaluation
            for i in range(n):
                for j in range(i + 1, n):
                    cij = workload.get_opt_seq_cost([i, j])
                    cji = workload.get_opt_seq_cost([j, i])
                    w = float(cji) - float(cij)  # positive => i before j
                    W[i, j] = w
                    W[j, i] = -w
        else:
            # Sampled pairs to control time
            rngW = np.random.default_rng(123456)
            # Seed with near-adjacent pairs for coverage
            seen = set()
            for i in range(n - 1):
                seen.add((i, i + 1))
            target = min(max_pairs_large, (n * (n - 1)) // 2)
            while len(seen) < target:
                i = int(rngW.integers(0, n))
                j = int(rngW.integers(0, n))
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                seen.add((a, b))
            for i, j in seen:
                cij = workload.get_opt_seq_cost([i, j])
                cji = workload.get_opt_seq_cost([j, i])
                w = float(cji) - float(cij)
                W[i, j] = w
                W[j, i] = -w
        np.fill_diagonal(W, 0.0)
        return W

    def vectorized_order_from_W(W):
        nloc = W.shape[0]
        # Initial order: Copeland/net-score (sum of outgoing weights)
        scores = W.sum(axis=1)
        init_perm = np.argsort(-scores, kind="mergesort")
        # Precompute strict upper-triangular selector for einsum scoring
        U = np.triu(np.ones((nloc, nloc), dtype=np.float64), 1)

        def pw_score(perm_arr):
            # Score = sum_{i<j} W[perm[i], perm[j]]
            Wp = W[np.ix_(perm_arr, perm_arr)]
            return float(np.einsum("ij,ij->", Wp, U, optimize=True))

        perm = init_perm.copy()
        best_score = pw_score(perm)
        start_time_ls = time.time()
        # Local-search parameters
        ls_time_cap = 0.25 + min(0.45, 0.006 * nloc)  # short, C-backed ops dominate
        no_improve_rounds = 0

        while time.time() - start_time_ls < ls_time_cap and no_improve_rounds < 3:
            improved = False
            # 1) Adjacent swap first-improvement
            for i in range(nloc - 1):
                cand = perm.copy()
                cand[i], cand[i + 1] = cand[i + 1], cand[i]
                sc = pw_score(cand)
                if sc > best_score + 1e-12:
                    perm = cand
                    best_score = sc
                    improved = True
                    break
            if improved:
                no_improve_rounds = 0
                continue

            # 2) Targeted reinsertions (sampled) using full recomputation (fast einsum)
            K = min(max(3 * nloc, 60), 200)  # evaluation budget
            rngls = np.random.default_rng(999)
            tried = 0
            best_cand = None
            best_cand_score = best_score
            while tried < K:
                i = int(rngls.integers(0, nloc))
                j = int(rngls.integers(0, nloc))
                if j == i:
                    continue
                cand = perm.copy()
                x = cand[i]
                if j < i:
                    cand[j + 1 : i + 1] = cand[j:i]
                    cand[j] = x
                else:
                    cand[i:j] = cand[i + 1 : j + 1]
                    cand[j] = x
                sc = pw_score(cand)
                tried += 1
                if sc > best_cand_score + 1e-12:
                    best_cand_score = sc
                    best_cand = cand
            if best_cand is not None:
                perm = best_cand
                best_score = best_cand_score
                improved = True
                no_improve_rounds = 0
                continue

            # 3) Short block reversal samples
            if nloc >= 4:
                B = min(40, nloc)
                rngblk = np.random.default_rng(2024)
                for _ in range(B):
                    a = int(rngblk.integers(0, nloc - 1))
                    b = int(rngblk.integers(a + 1, min(nloc, a + 6)))  # small blocks
                    cand = perm.copy()
                    cand[a : b + 1] = cand[a : b + 1][::-1]
                    sc = pw_score(cand)
                    if sc > best_score + 1e-12:
                        perm = cand
                        best_score = sc
                        improved = True
                        break
            if improved:
                no_improve_rounds = 0
            else:
                no_improve_rounds += 1

        return perm

    # Run pairwise-einsum local search and integrate candidate if it improves true objective
    try:
        W = build_pairwise_W(n, max_pairs_large=15000)
        perm_pw = vectorized_order_from_W(W)
        seq_pw = perm_pw.tolist()
        cost_pw = workload.get_opt_seq_cost(seq_pw)
        if best_overall_seq is None or cost_pw < best_overall_cost:
            best_overall_cost = cost_pw
            best_overall_seq = seq_pw
    except Exception:
        # If anything goes wrong, skip this stage without failing
        pass

    # Quick true-cost polishing atop the best-so-far sequence
    if best_overall_seq is not None:
        current_cost = best_overall_cost
        # A couple of adjacent-swap passes (cheap, focused on local conflicts)
        for _ in range(2):
            improved = False
            i = 0
            while i < len(best_overall_seq) - 1:
                cand = best_overall_seq[:]
                cand[i], cand[i + 1] = cand[i + 1], cand[i]
                cost = workload.get_opt_seq_cost(cand)
                if cost < current_cost:
                    best_overall_seq = cand
                    current_cost = cost
                    improved = True
                i += 1
            if not improved:
                break

        # Sampled insertion improvement
        improved_seq, improved_cost = improve_by_insertions(
            best_overall_seq, current_cost, max_iters=min(150, 5 * len(best_overall_seq))
        )
        if improved_cost < current_cost:
            best_overall_seq = improved_seq
            best_overall_cost = improved_cost
        else:
            best_overall_cost = current_cost

    # Simulated Annealing / Iterated Local Search refinement with incremental evaluation
    # Build incremental prefix states to allow O(k) evaluation from changed prefix
    use_incremental = hasattr(workload, "get_incremental_seq_cost")

    def build_prefix_states(seq):
        if not use_incremental:
            return None, None
        prefix_kms = []
        prefix_costs = []
        km = {}
        cost = 0
        prefix_kms.append(km.copy())
        prefix_costs.append(cost)
        for t in seq:
            km, cost = workload.get_incremental_seq_cost(t, km.copy(), cost)
            prefix_kms.append(km)
            prefix_costs.append(cost)
        return prefix_kms, prefix_costs

    def eval_from_prefix(seq, pivot, prefix_kms, prefix_costs):
        if not use_incremental:
            return workload.get_opt_seq_cost(seq)
        if pivot < 0:
            pivot = 0
        # Safety for boundaries
        pivot = min(max(pivot, 0), len(seq))
        km = prefix_kms[pivot].copy()
        cost = prefix_costs[pivot]
        for t in seq[pivot:]:
            km, cost = workload.get_incremental_seq_cost(t, km.copy(), cost)
        return cost

    # Pairwise net-win weights to bias move proposals
    def build_pairwise_weights(n, max_pairs=4000):
        weights = {}
        try:
            if n <= 40:
                for i in range(n):
                    for j in range(n):
                        if i == j:
                            continue
                        cij = workload.get_opt_seq_cost([i, j])
                        cji = workload.get_opt_seq_cost([j, i])
                        # Positive means i before j is better than j before i
                        weights[(i, j)] = float(cji) - float(cij)
            else:
                # Sample a limited number of pairs for larger n
                total = min(max_pairs, n * (n - 1))
                seen = set()
                tries = 0
                rng_local = np.random.default_rng(12345)
                while len(seen) < total and tries < total * 3:
                    i = int(rng_local.integers(0, n))
                    j = int(rng_local.integers(0, n))
                    if i == j or (i, j) in seen:
                        tries += 1
                        continue
                    cij = workload.get_opt_seq_cost([i, j])
                    cji = workload.get_opt_seq_cost([j, i])
                    weights[(i, j)] = float(cji) - float(cij)
                    seen.add((i, j))
        except Exception:
            # If anything goes wrong, fall back to empty weights (uniform sampling)
            weights = {}
        return weights

    # Initialize RNG for reproducibility
    seed = int(num_seqs) if num_seqs is not None else 42
    rng = np.random.default_rng(seed)

    # Initialize annealing state from best found so far (or identity)
    curr_seq = best_overall_seq[:] if best_overall_seq is not None else list(range(n))
    curr_cost = best_overall_cost if best_overall_seq is not None else workload.get_opt_seq_cost(curr_seq)
    best_seq = curr_seq[:]
    best_cost = curr_cost

    prefix_kms, prefix_costs = build_prefix_states(curr_seq)

    weights = build_pairwise_weights(n, max_pairs=3000)

    # Temperature schedule and time budget
    # Scale initial temperature roughly to average per-position contribution
    T0 = max(5.0, curr_cost / max(4.0, n / 4.0))
    T = T0
    alpha = 0.997  # geometric cooling
    # Time budget scales with num_seqs and n, but bounded to keep runtime sane
    tb = 0.25 + 0.1 * (float(num_seqs) if num_seqs is not None else 6.0) + 0.004 * n
    time_budget = max(0.30, min(2.0, tb))
    end_time = time.time() + time_budget
    no_improve = 0
    iters = 0

    def propose_swap(seq):
        m = len(seq)
        # Try a few biased attempts guided by pairwise weights
        for _ in range(5):
            i = int(rng.integers(0, m - 1))
            j = int(rng.integers(i + 1, m))
            a = seq[i]
            b = seq[j]
            # If weight suggests b should precede a (negative score), swapping is promising
            score = weights.get((a, b), 0.0)
            if score < 0.0:
                return i, j, 'swap'
        # Fallback to uniform swap
        i = int(rng.integers(0, m - 1))
        j = int(rng.integers(i + 1, m))
        return i, j, 'swap'

    def propose_reinsert(seq):
        m = len(seq)
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m))
        while j == i:
            j = int(rng.integers(0, m))
        return i, j, 'move'

    # Simulated Annealing main loop
    while time.time() < end_time:
        iters += 1
        if rng.random() < 0.6:
            i, j, kind = propose_swap(curr_seq)
            new_seq = curr_seq[:]
            new_seq[i], new_seq[j] = new_seq[j], new_seq[i]
            pivot = i
        else:
            i, j, kind = propose_reinsert(curr_seq)
            new_seq = curr_seq[:]
            x = new_seq.pop(i)
            new_seq.insert(j, x)
            pivot = min(i, j)

        # Incremental evaluation from the pivot index
        new_cost = eval_from_prefix(new_seq, pivot, prefix_kms, prefix_costs) if use_incremental else workload.get_opt_seq_cost(new_seq)
        delta = new_cost - curr_cost

        # Acceptance rule
        if delta <= 0 or (rng.random() < np.exp(-float(delta) / float(T))):
            curr_seq = new_seq
            curr_cost = new_cost
            # Rebuild prefix states for the new current sequence (ensures correctness)
            prefix_kms, prefix_costs = build_prefix_states(curr_seq) if use_incremental else (None, None)
            if curr_cost < best_cost:
                best_cost = curr_cost
                best_seq = curr_seq[:]
                no_improve = 0
            else:
                no_improve += 1
        else:
            no_improve += 1

        # Cooling
        T *= alpha

        # Occasional reheating and small perturbation to escape local minima
        if no_improve > 1000:
            T = min(T0, T * 1.5)
            # Small random perturbation (reinsertion)
            m = len(curr_seq)
            if m >= 2:
                a = int(rng.integers(0, m))
                b = int(rng.integers(0, m))
                if a != b:
                    tmp = curr_seq[:]
                    val = tmp.pop(a)
                    tmp.insert(b, val)
                    tmp_cost = eval_from_prefix(tmp, min(a, b), prefix_kms, prefix_costs) if use_incremental else workload.get_opt_seq_cost(tmp)
                    if tmp_cost <= curr_cost:
                        curr_seq = tmp
                        curr_cost = tmp_cost
                        prefix_kms, prefix_costs = build_prefix_states(curr_seq) if use_incremental else (None, None)
            no_improve = 0

    return best_cost, best_seq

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
