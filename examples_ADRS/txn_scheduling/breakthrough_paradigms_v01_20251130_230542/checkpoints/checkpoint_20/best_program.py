# EVOLVE-BLOCK-START

import time
import random
import math

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Hybrid metaheuristic to minimize makespan with better seeds and neighborhoods:
    - Seeds: identity, reverse, greedy, GRASP-style greedy, random
    - SA with adaptive neighbor sampling and reheating
    - Post-SA local search with adjacent swap, bounded relocate, and small block moves
    - Global cost caching to reduce expensive evaluations

    Returns:
        Tuple of (lowest makespan, corresponding schedule)
    """
    n = workload.num_txns
    txns = list(range(n))

    if n <= 1:
        seq = txns[:]
        return workload.get_opt_seq_cost(seq), seq

    # Cache for cost evaluations to avoid repeated expensive calls
    cost_cache = {}

    def eval_cost(seq):
        key = tuple(seq)
        c = cost_cache.get(key)
        if c is None:
            c = workload.get_opt_seq_cost(seq)
            cost_cache[key] = c
        return c

    def random_neighbor(seq):
        # Generate a neighbor via swap, relocation, short segment reversal, or small block move
        s = seq[:]
        if n < 2:
            return s
        op = random.randint(0, 3)
        if op == 0:
            # swap two positions
            i, j = random.sample(range(n), 2)
            s[i], s[j] = s[j], s[i]
        elif op == 1:
            # relocate one element
            i, j = random.sample(range(n), 2)
            v = s.pop(i)
            s.insert(j, v)
        elif op == 2:
            # reverse a small segment to limit disruption
            i, j = sorted(random.sample(range(n), 2))
            if j - i > 6:
                j = i + 6
            s[i:j + 1] = reversed(s[i:j + 1])
        else:
            # move a small block (length 2-4) somewhere else
            if n >= 3:
                i = random.randrange(0, n - 1)
                max_len = min(4, n - i)
                L = random.randint(2, max_len) if max_len >= 2 else 1
                j = i + L
                block = s[i:j]
                rest = s[:i] + s[j:]
                k = random.randrange(0, len(rest) + 1)
                s = rest[:k] + block + rest[k:]
        return s

    def sample_neighbor(seq, T, T0):
        # Adapt the number of samples based on temperature and problem size
        temp_ratio = T / max(T0, 1e-9)
        if temp_ratio > 0.6:
            k = 2
        elif temp_ratio > 0.3:
            k = 3
        else:
            k = 4
        if n > 60:
            k += 1
        best_s = None
        best_c = float("inf")
        for _ in range(k):
            cand = random_neighbor(seq)
            c = eval_cost(cand)
            if c < best_c:
                best_c = c
                best_s = cand
        return best_s, best_c

    def greedy_seed(max_candidates=None):
        # Incrementally build a sequence by picking the next txn that yields lowest cost
        remaining = set(txns)
        seq = []
        while remaining:
            candidates = list(remaining)
            if max_candidates is not None and len(candidates) > max_candidates:
                candidates = random.sample(candidates, max_candidates)
            best_t = None
            best_c = float("inf")
            # Fixed tail order to make evaluations comparable
            for t in candidates:
                tail = sorted(remaining - {t})
                cand = seq + [t] + tail
                c = eval_cost(cand)
                if c < best_c:
                    best_c = c
                    best_t = t
            seq.append(best_t)
            remaining.remove(best_t)
        return seq, eval_cost(seq)

    def greedy_seed_grasp(beta=0.3, max_candidates=None):
        # GRASP-style greedy: choose randomly among the top r candidates each step
        remaining = set(txns)
        seq = []
        while remaining:
            candidates = list(remaining)
            if max_candidates is not None and len(candidates) > max_candidates:
                candidates = random.sample(candidates, max_candidates)
            scored = []
            for t in candidates:
                tail = sorted(remaining - {t})
                cand = seq + [t] + tail
                c = eval_cost(cand)
                scored.append((c, t))
            scored.sort(key=lambda x: x[0])
            r = max(1, int(beta * len(scored)))
            cmin = scored[0][0]
            # pick among those within the top r or within 5% of best (for robustness)
            pool = [p for p in scored[:r] if p[0] <= cmin * 1.05] or scored[:r]
            chosen = random.choice(pool)[1]
            seq.append(chosen)
            remaining.remove(chosen)
        return seq, eval_cost(seq)

    def quick_local_search(seq, max_moves=None):
        # Fast stochastic improvement: try random improving moves up to a cap
        s_best = seq[:]
        c_best = eval_cost(s_best)
        moves = 0
        cap = max_moves if max_moves is not None else max(50, 5 * n)
        while moves < cap:
            moves += 1
            cand = random_neighbor(s_best)
            c = eval_cost(cand)
            if c < c_best:
                s_best, c_best = cand, c
        return s_best, c_best

    def local_search(seq):
        # Variable neighborhood descent: adjacent swap, bounded relocate, small block relocate, sampled pair swaps
        best_seq = seq[:]
        best_cost = eval_cost(best_seq)
        improved = True
        max_passes = 3  # limit to keep runtime reasonable
        pass_no = 0

        while improved and pass_no < max_passes:
            improved = False
            pass_no += 1

            # Pass 1: adjacent swaps
            i = 0
            while i < n - 1:
                s = best_seq[:]
                s[i], s[i + 1] = s[i + 1], s[i]
                c = eval_cost(s)
                if c < best_cost:
                    best_seq, best_cost = s, c
                    improved = True
                    if i > 0:
                        i -= 1
                    continue
                i += 1

            # Pass 2: bounded relocations within a window
            window = max(2, int(math.sqrt(n)))
            made_move = False
            for i in range(n):
                start = max(0, i - window)
                end = min(n, i + window + 1)
                for j in range(start, end):
                    if j == i:
                        continue
                    s = best_seq[:]
                    v = s.pop(i)
                    s.insert(j, v)
                    c = eval_cost(s)
                    if c < best_cost:
                        best_seq, best_cost = s, c
                        improved = True
                        made_move = True
                        break
                if made_move:
                    break

            # Pass 3: small block relocate within window (length 2-3)
            if not improved and n >= 3:
                window = max(2, int(math.sqrt(n)))
                for L in (3, 2):
                    moved = False
                    for i in range(0, n - L + 1):
                        start = max(0, i - window)
                        end = min(n - L + 1, i + window + 1)
                        for ins in range(start, end):
                            if ins == i:
                                continue
                            s = best_seq[:]
                            block = s[i:i + L]
                            rest = s[:i] + s[i + L:]
                            ins_pos = min(ins, len(rest))
                            s = rest[:ins_pos] + block + rest[ins_pos:]
                            c = eval_cost(s)
                            if c < best_cost:
                                best_seq, best_cost = s, c
                                improved = True
                                moved = True
                                break
                        if moved:
                            break
                    if moved:
                        break

            # Pass 4: sampled non-adjacent pair swaps
            if not improved and n > 5:
                max_pairs = min(5 * n, 1500)
                best_pair_seq = None
                best_pair_cost = best_cost
                for _ in range(max_pairs):
                    i, j = sorted(random.sample(range(n), 2))
                    if j == i:
                        continue
                    s = best_seq[:]
                    s[i], s[j] = s[j], s[i]
                    c = eval_cost(s)
                    if c < best_pair_cost:
                        best_pair_cost = c
                        best_pair_seq = s
                        # accept first improvement to keep it fast
                        break
                if best_pair_seq is not None and best_pair_cost < best_cost:
                    best_seq, best_cost = best_pair_seq, best_pair_cost
                    improved = True

        return best_seq, best_cost

    # Generate initial seeds
    seeds = []

    # Greedy and GRASP seeds for small/medium n (bounded to keep runtime manageable)
    if n <= 60:
        try:
            s, c = greedy_seed()
            seeds.append((s, c))
        except Exception:
            pass
        try:
            s2, c2 = greedy_seed_grasp(beta=0.35)
            seeds.append((s2, c2))
        except Exception:
            pass

    # Identity and reverse sequences as deterministic baselines
    id_seq = txns[:]
    seeds.append((id_seq, eval_cost(id_seq)))
    rev_seq = txns[::-1]
    seeds.append((rev_seq, eval_cost(rev_seq)))

    # Random seeds (will add more during restarts)
    def random_seed():
        s = random.sample(txns, n)
        # quick polish to make random seeds stronger without heavy compute
        rs, rc = quick_local_search(s, max_moves=max(30, 3 * n // 2))
        return rs, rc

    # Select number of restarts
    restarts = max(1, int(num_seqs) if num_seqs is not None else 1)

    # Initialize with best seed so far
    if not seeds:
        seeds.append(random_seed())
    best_overall_seq, best_overall_cost = min(seeds, key=lambda x: x[1])

    # SA parameters (scaled with n) - slightly fewer steps to budget for stronger neighbors
    base_steps = max(200, min(45 * n, 1200))

    for restart in range(restarts):
        # Choose starting sequence
        if restart < len(seeds):
            current_seq = seeds[restart][0][:]
            current_cost = seeds[restart][1]
        else:
            current_seq, current_cost = random_seed()

        best_local_seq = current_seq[:]
        best_local_cost = current_cost

        # Adaptive initial temperature based on initial cost
        T0 = max(1.0, 0.08 * current_cost)
        alpha = 0.99
        T = T0

        steps = base_steps
        no_improve_steps = 0
        plateau_reheat = max(40, n // 2)

        for step in range(steps):
            # Sample a few neighbors to bias toward promising directions
            neighbor, neighbor_cost = sample_neighbor(current_seq, T, T0)
            delta = neighbor_cost - current_cost

            accept = False
            if delta <= 0:
                accept = True
            else:
                # SA acceptance
                accept_prob = math.exp(-delta / max(T, 1e-9))
                if random.random() < accept_prob:
                    accept = True

            if accept:
                current_seq = neighbor
                current_cost = neighbor_cost
                if current_cost < best_local_cost:
                    best_local_cost = current_cost
                    best_local_seq = current_seq[:]
                    no_improve_steps = 0
                else:
                    no_improve_steps += 1
            else:
                no_improve_steps += 1

            # Temperature decay
            T *= alpha

            # Reheating and perturbation on plateau
            if no_improve_steps > plateau_reheat:
                # Reheat temperature and shake solution with a few random moves
                T = max(T, 0.5 * T0)
                shakes = min(5, max(2, n // 20))
                shaken = current_seq[:]
                for _ in range(shakes):
                    shaken = random_neighbor(shaken)
                shaken_cost = eval_cost(shaken)
                if shaken_cost <= current_cost:
                    current_seq, current_cost = shaken, shaken_cost
                no_improve_steps = 0

            # Early stopping if prolonged plateau after reheats
            if no_improve_steps > max(60, n):
                break

            if getattr(workload, "debug", False) and step % max(1, steps // 10) == 0:
                print(f"[Restart {restart+1}/{restarts}] Step {step}/{steps}, Temp={T:.4f}, Best={best_local_cost}")

        # Post-anneal local refinement
        refined_seq, refined_cost = local_search(best_local_seq)
        if refined_cost < best_local_cost:
            best_local_seq, best_local_cost = refined_seq, refined_cost

        if best_local_cost < best_overall_cost:
            best_overall_cost = best_local_cost
            best_overall_seq = best_local_seq[:]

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