# EVOLVE-BLOCK-START

import time
import random
from functools import lru_cache

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Find a low-makespan schedule using a cached beam search with pruning,
    state deduplication, adaptive widths, and a light local search refinement.

    Returns:
        Tuple of (lowest makespan, corresponding schedule)
    """
    num_txns = workload.num_txns
    if num_txns == 0:
        return 0, []
    if num_txns == 1:
        return workload.get_opt_seq_cost([0]), [0]

    # Cached evaluation of partial sequences to drastically reduce repeated cost calls
    @lru_cache(maxsize=200000)
    def cost_of(seq_tuple):
        return workload.get_opt_seq_cost(list(seq_tuple))

    # Parameters derived from inputs/problem size
    restarts = max(1, int(num_seqs))
    base_beam_width = max(2, min(12, int(num_seqs) if isinstance(num_seqs, int) else 8))
    # Branching factor: limit children per node
    base_branch = max(2, min(10, num_txns // 2 if num_txns > 6 else num_txns))

    best_overall_cost = float("inf")
    best_overall_seq = None

    all_txns = tuple(range(num_txns))

    # Better seeds: evaluate all singleton starts and pick best as seeds
    initial_candidates = []
    for t in all_txns:
        c = cost_of((t,))
        remaining = set(all_txns)
        remaining.remove(t)
        # store sequence as tuple to reduce conversions and for cache friendliness
        initial_candidates.append((c, (t,), remaining))
    initial_candidates.sort(key=lambda x: x[0])

    for r in range(restarts):
        # Choose the r-th best seed, fallback to random if out of range
        if r < len(initial_candidates):
            cost, seq, remaining = initial_candidates[r]
        else:
            t = random.randrange(num_txns)
            seq = (t,)
            remaining = set(all_txns)
            remaining.remove(t)
            cost = cost_of((t,))

        # Seed an early upper bound by completing the current seed randomly (once per restart)
        if remaining:
            rem_list = list(remaining)
            random.shuffle(rem_list)
            trial_full = seq + tuple(rem_list)
            trial_cost = cost_of(trial_full)
            if trial_cost < best_overall_cost:
                best_overall_cost = trial_cost
                best_overall_seq = trial_full

        beam = [(cost, seq, remaining)]

        # Expand beam until sequences are complete
        while True:
            # If beam already consists of full sequences, stop
            if all(len(seq) == num_txns for _, seq, _ in beam):
                break

            # Depth for adaptive widths (min across beam)
            current_depth = min(len(seq) for _, seq, _ in beam)
            # Wider early, narrower later
            keep_k = max(2, int(base_beam_width * (1.1 - 0.5 * (current_depth / max(1, num_txns)))))

            # Build next layer with state deduplication across parents
            next_full = []
            state_best = {}  # (frozenset(remaining), last_txn) -> (cost, seq_tuple, remaining_set)

            for cost, seq, remaining in beam:
                if not remaining:
                    next_full.append((cost, seq, remaining))
                    continue

                # Monotonic pruning: if this partial is already worse than the best complete, skip
                if best_overall_seq is not None and cost >= best_overall_cost:
                    continue

                rem_list = list(remaining)

                # Limit candidate evaluations per parent by sampling a superset then selecting top children
                sample_cap = base_branch * 3
                if len(rem_list) > sample_cap:
                    candidates = random.sample(rem_list, sample_cap)
                else:
                    candidates = rem_list

                evaluated = []
                prefix_tuple = seq
                for nxt in candidates:
                    new_seq_tuple = prefix_tuple + (nxt,)
                    new_cost = cost_of(new_seq_tuple)

                    # Global pruning using current best complete cost
                    if best_overall_seq is not None and new_cost >= best_overall_cost:
                        continue

                    new_remaining = set(remaining)
                    new_remaining.remove(nxt)
                    evaluated.append((new_cost, new_seq_tuple, new_remaining))

                if not evaluated:
                    continue

                # Keep best few children for this parent (adaptive branching)
                evaluated.sort(key=lambda x: x[0])
                child_cap = max(2, int(base_branch * (1.1 - 0.5 * (current_depth / max(1, num_txns)))))
                child_keep = min(child_cap, len(evaluated))
                for item in evaluated[:child_keep]:
                    new_cost, new_seq_tuple, new_remaining = item
                    state_key = (frozenset(new_remaining), new_seq_tuple[-1])
                    prev = state_best.get(state_key)
                    if prev is None or new_cost < prev[0]:
                        state_best[state_key] = (new_cost, new_seq_tuple, new_remaining)

            # Merge deduplicated partials with completed ones
            next_beam = next_full + list(state_best.values())

            if not next_beam:
                break

            # Prune to keep beam width, favoring lower cost partials
            import heapq
            beam = heapq.nsmallest(min(keep_k, len(next_beam)), next_beam, key=lambda x: x[0])

        # From completed sequences, pick best in this restart
        for c, s, _ in beam:
            if len(s) == num_txns:
                if c < best_overall_cost:
                    best_overall_cost = c
                    best_overall_seq = s

    # Local search refinement: fast hill-climb using adjacent swaps and a few random/insertion swaps
    if best_overall_seq is not None:
        best_seq = list(best_overall_seq)
        best_cost = best_overall_cost

        # Single pass of adjacent swaps, accept improving moves immediately
        i = 0
        while i < num_txns - 1:
            cand = best_seq[:]
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            c = cost_of(tuple(cand))
            if c < best_cost:
                best_cost = c
                best_seq = cand
                if i > 0:
                    i -= 1
                else:
                    i += 1
            else:
                i += 1

        # A few random 2-swap improvements (budgeted)
        attempts = min(2 * num_txns, 200)
        for _ in range(attempts):
            a = random.randrange(num_txns)
            b = random.randrange(num_txns)
            if a == b:
                continue
            if a > b:
                a, b = b, a
            cand = best_seq[:]
            cand[a], cand[b] = cand[b], cand[a]
            c = cost_of(tuple(cand))
            if c < best_cost:
                best_cost = c
                best_seq = cand

        # Very light random insertion moves (budgeted and only accept-improving)
        ins_attempts = min(num_txns, 20)
        for _ in range(ins_attempts):
            if num_txns < 3:
                break
            a = random.randrange(num_txns)
            b = random.randrange(num_txns - 1)
            if b >= a:
                b += 1
            if a == b:
                continue
            cand = best_seq[:]
            val = cand.pop(a)
            cand.insert(b, val)
            c = cost_of(tuple(cand))
            if c < best_cost:
                best_cost = c
                best_seq = cand

        best_overall_seq = best_seq
        best_overall_cost = best_cost

    # Fallback in the unlikely case we didn't produce a full sequence
    if best_overall_seq is None:
        # Produce a random permutation as fallback
        seq = list(range(num_txns))
        random.shuffle(seq)
        best_overall_seq = seq
        best_overall_cost = workload.get_opt_seq_cost(seq)

    # Ensure output types: list sequence
    if isinstance(best_overall_seq, tuple):
        best_overall_seq = list(best_overall_seq)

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