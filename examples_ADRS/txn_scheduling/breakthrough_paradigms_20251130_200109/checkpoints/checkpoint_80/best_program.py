# EVOLVE-BLOCK-START

import time
import random
import numpy as np
try:
    from scipy.optimize import linear_sum_assignment as scipy_lsa
except Exception:
    scipy_lsa = None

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

        # Pick the best few partials and greedy-complete them, return the best completion
        beam.sort(key=lambda x: x[0])
        topk = min(2, len(beam))
        best_pair = (float("inf"), None)
        for idx in range(topk):
            _, pref, rem = beam[idx]
            c_fin, seq_fin = greedy_complete_with_lookahead(pref, rem)
            if c_fin < best_pair[0]:
                best_pair = (c_fin, seq_fin)
        return best_pair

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
                    insert_at = j if j < i else (j - 1)
                    cand.insert(max(0, min(insert_at, len(cand))), moved)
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

        # BREAKTHROUGH: Weighted feedback-arc removal (greedy net-win peel) using numpy.argsort
        def _netwin_peel_candidates(M_local):
            n = M_local.shape[0]
            if n == 0:
                return []
            # Net score: sum of margins to others (row sums)
            net = np.sum(M_local, axis=1).astype(float)
            # Conflict proxies from M to stabilize noisy nets
            deg = (np.abs(M_local) > 0).sum(axis=1).astype(float) - 1.0
            deg = np.maximum(deg, 0.0)
            deg_norm = deg / deg.max() if float(deg.max()) > 0 else deg
            abs_row = np.sum(np.abs(M_local), axis=1)
            abs_norm = abs_row / abs_row.max() if float(abs_row.max()) > 0 else abs_row
            alphas = [0.0, 0.15, 0.3]
            orders = []

            def remove_min_to_back(net_base):
                net_cur = net_base.copy()
                mask = np.ones(n, dtype=bool)
                res = [None] * n
                end = n - 1
                while end >= 0:
                    pick = int(np.argmin(np.where(mask, net_cur, np.inf)))
                    res[end] = pick
                    mask[pick] = False
                    end -= 1
                    if end >= 0:
                        # Update nets after removing 'pick'
                        col = M_local[:, pick]
                        net_cur[mask] = net_cur[mask] - col[mask]
                return res

            def remove_max_to_front(net_base):
                net_cur = net_base.copy()
                mask = np.ones(n, dtype=bool)
                res = [None] * n
                start = 0
                while start < n:
                    pick = int(np.argmax(np.where(mask, net_cur, -np.inf)))
                    res[start] = pick
                    mask[pick] = False
                    start += 1
                    if start < n:
                        col = M_local[:, pick]
                        net_cur[mask] = net_cur[mask] - col[mask]
                return res

            def peel_front_back(net_base, start_with='max'):
                net_cur = net_base.copy()
                mask = np.ones(n, dtype=bool)
                res = [None] * n
                left, right = 0, n - 1
                turn_max = (start_with == 'max')
                while left <= right:
                    if turn_max:
                        pick = int(np.argmax(np.where(mask, net_cur, -np.inf)))
                        res[left] = pick
                        left += 1
                    else:
                        pick = int(np.argmin(np.where(mask, net_cur, np.inf)))
                        res[right] = pick
                        right -= 1
                    mask[pick] = False
                    if left <= right:
                        col = M_local[:, pick]
                        net_cur[mask] = net_cur[mask] - col[mask]
                    turn_max = not turn_max
                return res

            for alpha in alphas:
                net_adj = net * (1.0 + alpha * deg_norm) * (1.0 + 0.1 * abs_norm)
                # Simple net sort (numpy.argsort for speed and determinism)
                order_simple = list(np.argsort(-net_adj, kind="mergesort"))
                orders.append(order_simple)
                orders.append(list(reversed(order_simple)))
                # Greedy removal variants
                orders.append(remove_max_to_front(net_adj))
                orders.append(remove_min_to_back(net_adj))
                # Peel variants
                orders.append(peel_front_back(net_adj, start_with='max'))
                orders.append(peel_front_back(net_adj, start_with='min'))
            # Deduplicate
            uniq = []
            seen_loc = set()
            for o in orders:
                t = tuple(o)
                if len(o) == n and t not in seen_loc:
                    seen_loc.add(t)
                    uniq.append(o)
            return uniq

        try:
            peel_orders = _netwin_peel_candidates(M)
            for po in peel_orders:
                if len(po) == num_txns:
                    candidates.append(po)
        except Exception:
            pass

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

        # Hungarian surrogate assignment based on pairwise margins
        def _solve_assignment(C):
            # Ensure finite float64 cost matrix with non-negative entries
            C = np.asarray(C, dtype=np.float64)
            C = np.where(np.isfinite(C), C, 0.0)
            C = C - np.min(C)
            # Try SciPy if available
            try:
                if scipy_lsa is not None:
                    r, c = scipy_lsa(C)
                    return r, c
            except Exception:
                pass
            # Fallback: Hungarian algorithm (O(n^3)) for square matrices
            n, m = C.shape
            if n != m:
                k = max(n, m)
                CC = np.full((k, k), 0.0, dtype=np.float64)
                CC[:n, :m] = C
                C = CC
                n = m = k
            a = C
            u = np.zeros(n + 1)
            v = np.zeros(m + 1)
            p = np.zeros(m + 1, dtype=int)
            way = np.zeros(m + 1, dtype=int)
            for i in range(1, n + 1):
                p[0] = i
                j0 = 0
                minv = np.full(m + 1, np.inf)
                used = np.zeros(m + 1, dtype=bool)
                while True:
                    used[j0] = True
                    i0 = p[j0]
                    delta = np.inf
                    j1 = 0
                    for j in range(1, m + 1):
                        if not used[j]:
                            cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                            if cur < minv[j]:
                                minv[j] = cur
                                way[j] = j0
                            if minv[j] < delta:
                                delta = minv[j]
                                j1 = j
                    for j in range(0, m + 1):
                        if used[j]:
                            u[p[j]] += delta
                            v[j] -= delta
                        else:
                            minv[j] -= delta
                    j0 = j1
                    if p[j0] == 0:
                        break
                while True:
                    j1 = way[j0]
                    p[j0] = p[j1]
                    j0 = j1
                    if j0 == 0:
                        break
            ans = np.zeros(n, dtype=int)
            for j in range(1, m + 1):
                if p[j] != 0:
                    ans[p[j] - 1] = j - 1
            row_ind = np.arange(n)
            col_ind = ans
            return row_ind, col_ind

        def _hungarian_candidates(W):
            n = W.shape[0]
            if n == 0:
                return []
            # Use top-k strongest pairwise margins for stability
            absW = np.abs(W)
            topk = min(n - 1, max(5, n // 3))
            D_plus = np.zeros(n)
            D_minus = np.zeros(n)
            for i in range(n):
                idx = np.argsort(-absW[i])
                idx = [j for j in idx if j != i][:topk]
                if idx:
                    wrow = W[i, idx]
                    D_plus[i] = float(np.sum(np.maximum(0.0, wrow)))
                    D_minus[i] = float(np.sum(np.maximum(0.0, -wrow)))
            # Construct several surrogate cost matrices with different decay strengths
            alphas = [2.0 / max(1, n), 3.0 / max(1, n), 5.0 / max(1, n)]
            cands = []
            for alpha in alphas:
                p_idx = np.arange(n, dtype=float)
                g_early = np.exp(-alpha * p_idx)
                g_early = (g_early - g_early.min()) / (g_early.max() - g_early.min() + 1e-12)
                g_late = 1.0 - g_early
                # Dual surrogate: early for D_plus, late for D_minus
                C_dual = np.zeros((n, n), dtype=np.float64)
                for i in range(n):
                    C_dual[i, :] = -D_plus[i] * g_early - D_minus[i] * g_late
                r, c = _solve_assignment(C_dual)
                pos = {int(rk): int(ck) for rk, ck in zip(r, c) if rk < n and ck < n}
                order = sorted(range(n), key=lambda i: pos.get(i, n + 999))
                if len(order) == n:
                    cands.append(order)
                # Simple Borda-like surrogate using net margins (for diversity)
                S = W.sum(axis=1)
                C_simple = np.zeros((n, n), dtype=np.float64)
                for i in range(n):
                    C_simple[i, :] = -S[i] * g_early
                r2, c2 = _solve_assignment(C_simple)
                pos2 = {int(rk): int(ck) for rk, ck in zip(r2, c2) if rk < n and ck < n}
                order2 = sorted(range(n), key=lambda i: pos2.get(i, n + 999))
                if len(order2) == n:
                    cands.append(order2)
            # Deduplicate candidates
            uniq = []
            seen_loc = set()
            for o in cands:
                t = tuple(o)
                if t not in seen_loc:
                    seen_loc.add(t)
                    uniq.append(o)
            return uniq

        # Add Hungarian-derived candidates to the pool
        try:
            hungarian_orders = _hungarian_candidates(M)
            for hh in hungarian_orders:
                candidates.append(hh)
        except Exception:
            # Be robust to numerical issues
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

        # Ruin-and-recreate (Large Neighborhood Search) guided by conflicts and pairwise margins
        # - Compute impact scores using per-txn conflict counts and |M|-row-sums
        # - Iteratively remove top-K impactful txns and greedily reinsert them to minimize seq_cost
        def _extract_conflict_counts():
            # Attempt to parse read/write sets from workload metadata; robust fallbacks
            read_sets = [set() for _ in range(num_txns)]
            write_sets = [set() for _ in range(num_txns)]
            had_ops = False
            try:
                src = None
                if hasattr(workload, "workload"):
                    src = getattr(workload, "workload")
                elif hasattr(workload, "txns"):
                    src = getattr(workload, "txns")
                elif hasattr(workload, "transactions"):
                    src = getattr(workload, "transactions")
                ops_list = None
                if isinstance(src, dict):
                    # Try to preserve natural txn order if keys encode indices
                    try:
                        items = sorted(src.items(), key=lambda kv: int(''.join([ch for ch in str(kv[0]) if ch.isdigit()]) or 0))
                    except Exception:
                        items = list(src.items())
                    ops_list = [kv[1] for kv in items]
                elif isinstance(src, (list, tuple)):
                    ops_list = list(src)
                if ops_list is not None:
                    for i in range(min(num_txns, len(ops_list))):
                        ops = ops_list[i]
                        if isinstance(ops, str):
                            toks = ops.replace(',', ' ').split()
                        elif isinstance(ops, (list, tuple)):
                            toks = list(ops)
                        else:
                            continue
                        for tok in toks:
                            if not isinstance(tok, str):
                                continue
                            tok = tok.strip()
                            if not tok or '-' not in tok:
                                continue
                            op = tok[0]
                            if op not in ('r', 'w'):
                                continue
                            key = tok.split('-', 1)[1]
                            try:
                                keyv = int(key)
                            except Exception:
                                keyv = key
                            if op == 'r':
                                read_sets[i].add(keyv)
                            else:
                                write_sets[i].add(keyv)
                        if read_sets[i] or write_sets[i]:
                            had_ops = True
            except Exception:
                pass
            if not had_ops:
                return None
            from collections import defaultdict
            readers = defaultdict(set)
            writers = defaultdict(set)
            for i in range(num_txns):
                for k in read_sets[i]:
                    readers[k].add(i)
                for k in write_sets[i]:
                    writers[k].add(i)
            conflict = np.zeros(num_txns, dtype=float)
            for i in range(num_txns):
                s = set()
                for k in write_sets[i]:
                    s |= readers.get(k, set())
                    s |= writers.get(k, set())
                for k in read_sets[i]:
                    s |= writers.get(k, set())
                if i in s:
                    s.discard(i)
                conflict[i] = float(len(s))
            return conflict

        def _impact_scores(M):
            # Combine conflict counts and absolute pairwise margin sums
            cc = _extract_conflict_counts()
            if cc is None:
                # Fallback: use number of non-zero pairwise margins as proxy for conflicts
                cc = np.sum((np.abs(M) > 1e-9).astype(int), axis=1) - 1
                cc = np.maximum(cc, 0)
            pas = np.sum(np.abs(M), axis=1)
            # Normalize components
            cc_norm = cc / np.max(cc) if float(np.max(cc)) > 0 else cc
            pas_norm = pas / np.max(pas) if float(np.max(pas)) > 0 else pas
            alpha = 0.3
            return cc_norm + alpha * pas_norm

        def _greedy_reinsert_block(base_seq, block, impact=None):
            # Reinsert block txns one-by-one at the best position (by exact seq_cost)
            cur = list(base_seq)
            order = list(block)
            if impact is not None:
                order.sort(key=lambda t: -impact[t])
            for t in order:
                best_c = float("inf")
                best_pos = 0
                for pos in range(len(cur) + 1):
                    cand = cur[:pos] + [t] + cur[pos:]
                    c = seq_cost(cand)
                    if c < best_c:
                        best_c = c
                        best_pos = pos
                cur.insert(best_pos, t)
            return seq_cost(cur), cur

        def ruin_and_recreate(seed_seq, M, iters=60):
            n = len(seed_seq)
            if n <= 2:
                return seq_cost(seed_seq), list(seed_seq)
            impact = _impact_scores(M)
            order_imp = list(np.argsort(-impact, kind="mergesort"))
            K = max(2, int(np.sqrt(n)))
            K = min(K, max(2, n // 2))
            rnd = random.Random(1337)
            cur_seq = list(seed_seq)
            cur_cost = seq_cost(cur_seq)
            best_seq = list(cur_seq)
            best_cost = cur_cost
            iters = max(20, min(120, 6 * K))
            for it in range(iters):
                topk = min(2 * K, n)
                pool = order_imp[:topk]
                if len(pool) <= 1:
                    break
                if rnd.random() < 0.4 and len(pool) >= K:
                    block = rnd.sample(pool, k=K)
                else:
                    block = pool[:min(K, len(pool))]
                block_set = set(block)
                base = [t for t in cur_seq if t not in block_set]
                c_new, s_new = _greedy_reinsert_block(base, block, impact=impact)
                # Accept if improved; otherwise allow small prob acceptance for diversification
                if c_new < cur_cost or rnd.random() < 0.05:
                    cur_seq, cur_cost = s_new, c_new
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_seq = list(cur_seq)
                        # Quick local polish on improvements
                        best_cost, best_seq = local_adjacent_swaps(best_seq, max_passes=1)
                        best_cost, best_seq = local_reinsert(best_seq, max_passes=1, window=max(3, num_txns // 20))
                        cur_seq, cur_cost = best_seq, best_cost
                # Periodically reshuffle impact order slightly (deterministic tiny noise)
                if (it + 1) % max(5, K) == 0:
                    epsilon = 1e-8
                    order_imp = list(np.argsort(-(impact + epsilon), kind="mergesort"))
            # Final local refinements
            best_cost, best_seq = local_adjacent_swaps(best_seq, max_passes=1)
            best_cost, best_seq = local_reinsert(best_seq, max_passes=1, window=max(3, num_txns // 20))
            return best_cost, best_seq

        # Apply ruin-and-recreate starting from the best current solution (and its reverse for diversity)
        if best_overall_seq is not None and len(best_overall_seq) == num_txns:
            c_lns, s_lns = ruin_and_recreate(best_overall_seq, M)
            if c_lns < best_overall_cost:
                best_overall_cost, best_overall_seq = c_lns, s_lns
            rev_seed = list(reversed(best_overall_seq))
            c_lns2, s_lns2 = ruin_and_recreate(rev_seed, M)
            if c_lns2 < best_overall_cost:
                best_overall_cost, best_overall_seq = c_lns2, s_lns2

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
