# EVOLVE-BLOCK-START

import time
import random

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Get optimal schedule using greedy cost sampling strategy.

    Returns:
        Tuple of (lowest makespan, corresponding schedule)
    """
    def construct_schedule(alpha=0.35, sample_candidates=5):
        n = workload.num_txns
        all_txns = list(range(n))
        # Start with 1-2 random transactions
        start = random.randint(0, n - 1)
        seq = [start]
        remaining = set(all_txns)
        remaining.remove(start)
        if n > 1:
            second = random.choice(list(remaining))
            seq.append(second)
            remaining.remove(second)

        # Greedy randomized insertion (cheapest insertion with RCL)
        while remaining:
            candidates = random.sample(list(remaining), k=min(sample_candidates, len(remaining)))
            scored = []
            for t in candidates:
                best_cost = None
                best_pos = 0
                for pos in range(len(seq) + 1):
                    test_seq = seq[:pos] + [t] + seq[pos:]
                    cost = workload.get_opt_seq_cost(test_seq)
                    if best_cost is None or cost < best_cost:
                        best_cost = cost
                        best_pos = pos
                scored.append((t, best_pos, best_cost))

            # Build restricted candidate list (RCL)
            costs = [c for (_, _, c) in scored]
            cmin, cmax = min(costs), max(costs)
            threshold = cmin + alpha * (cmax - cmin) if cmax > cmin else cmin
            rcl = [item for item in scored if item[2] <= threshold]
            t, pos, _ = random.choice(rcl)
            seq.insert(pos, t)
            remaining.remove(t)
        return seq

    def local_search_2opt(seq, max_passes=2):
        best_seq = seq[:]
        best_cost = workload.get_opt_seq_cost(best_seq)
        improved = True
        passes = 0
        while improved and passes < max_passes:
            improved = False
            passes += 1
            # Adjacent swaps
            for i in range(len(best_seq) - 1):
                new_seq = best_seq[:]
                new_seq[i], new_seq[i + 1] = new_seq[i + 1], new_seq[i]
                new_cost = workload.get_opt_seq_cost(new_seq)
                if new_cost < best_cost:
                    best_seq, best_cost = new_seq, new_cost
                    improved = True
            # Random non-adjacent swaps
            for _ in range(min(10, len(best_seq))):
                i = random.randint(0, len(best_seq) - 1)
                j = random.randint(0, len(best_seq) - 1)
                if i == j:
                    continue
                if i > j:
                    i, j = j, i
                new_seq = best_seq[:]
                new_seq[i], new_seq[j] = new_seq[j], new_seq[i]
                new_cost = workload.get_opt_seq_cost(new_seq)
                if new_cost < best_cost:
                    best_seq, best_cost = new_seq, new_cost
                    improved = True
        return best_seq, best_cost

    iterations = max(1, int(num_seqs) if isinstance(num_seqs, int) else 10)
    best_cost = None
    best_seq = None
    for _ in range(iterations):
        seq = construct_schedule(alpha=0.35, sample_candidates=5)
        seq, cost = local_search_2opt(seq, max_passes=2)
        if best_cost is None or cost < best_cost:
            best_cost, best_seq = cost, seq

    assert len(set(best_seq)) == workload.num_txns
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