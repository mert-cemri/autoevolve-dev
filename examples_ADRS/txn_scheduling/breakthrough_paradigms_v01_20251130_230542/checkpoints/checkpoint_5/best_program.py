# EVOLVE-BLOCK-START

import time
import random
import math

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Hybrid search to minimize makespan:
    - Multiple seeded starts (identity, reverse, greedy, random)
    - Simulated annealing with sampled neighbors and caching
    - Post-anneal local search (adjacent swaps + bounded relocations)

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
        # Generate a neighbor via swap, insertion, or short segment reversal
        s = seq[:]
        if n < 2:
            return s
        op = random.randint(0, 2)
        if op == 0:
            # swap two positions
            i, j = random.sample(range(n), 2)
            s[i], s[j] = s[j], s[i]
        elif op == 1:
            # relocate one element
            i, j = random.sample(range(n), 2)
            v = s.pop(i)
            s.insert(j, v)
        else:
            # reverse a small segment to limit disruption
            i, j = sorted(random.sample(range(n), 2))
            if j - i > 6:
                j = i + 6
            s[i:j + 1] = reversed(s[i:j + 1])
        return s

    def sample_neighbor(seq, k=3):
        # Sample k random neighbors and pick the best (min cost)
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

    def local_search(seq):
        # Steepest-descent with two neighborhoods: adjacent swap and bounded relocate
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

        return best_seq, best_cost

    # Generate initial seeds
    seeds = []

    # Greedy seed for small/medium n
    if n <= 50:
        try:
            s, c = greedy_seed()
            seeds.append((s, c))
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
        return s, eval_cost(s)

    # Select number of restarts
    restarts = max(1, int(num_seqs) if num_seqs is not None else 1)

    # Initialize with best seed so far
    if not seeds:
        seeds.append(random_seed())
    best_overall_seq, best_overall_cost = min(seeds, key=lambda x: x[1])

    # SA parameters (scaled with n)
    base_steps = max(200, min(60 * n, 1500))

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

        for step in range(steps):
            # Sample a few neighbors to bias toward promising directions
            neighbor, neighbor_cost = sample_neighbor(current_seq, k=2)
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

            # Early stopping if plateau
            if no_improve_steps > max(50, n):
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