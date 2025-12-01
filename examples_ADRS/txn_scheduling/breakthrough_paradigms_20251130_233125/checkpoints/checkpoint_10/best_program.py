# EVOLVE-BLOCK-START

import time
import random

from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3


def get_best_schedule(workload, num_seqs):
    """
    Improved schedule search using multi-start beam search with incremental cost evaluation.
    Tries multiple randomized starts and keeps top-k partial schedules by incremental makespan.

    Returns:
        Tuple of (lowest makespan, corresponding schedule)
    """
    n = workload.num_txns
    if n <= 1:
        seq = list(range(n))
        return workload.get_opt_seq_cost(seq), seq

    # Beam parameters scale with problem size and keep runtime bounded
    beam_width = min(max(3, n // 4), 8)
    init_width = min(beam_width, n)
    candidate_sample_k = max(6, min(12, n))  # bound the branching factor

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
        # Initialize beam with multiple starting transactions
        all_txns = list(range(n))
        starts = random.sample(all_txns, init_width) if n > init_width else all_txns

        beam = []
        for t in starts:
            if use_incremental:
                km, c = workload.get_incremental_seq_cost(t, {}, 0)
            else:
                km, c = None, workload.get_opt_seq_cost([t])
            beam.append((c, [t], km))

        # Expand beam n-1 times to reach full sequences
        for _ in range(n - 1):
            new_beam = []
            for c, seq, km in beam:
                used = set(seq)
                remaining = [x for x in range(n) if x not in used]
                if not remaining:
                    new_beam.append((c, seq, km))
                    continue

                # Limit branching by sampling candidate extensions on large fronts
                cand = remaining if len(remaining) <= candidate_sample_k else random.sample(remaining, candidate_sample_k)

                for t in cand:
                    new_cost, new_km = eval_extend(seq, km, c, t)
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

    # Multi-start to escape local minima; num_seqs controls restarts
    restarts = max(5, int(num_seqs)) if num_seqs is not None else 5
    best_overall_cost = float("inf")
    best_overall_seq = None
    for _ in range(restarts):
        cost, seq = run_beam_search()
        if cost < best_overall_cost:
            best_overall_cost = cost
            best_overall_seq = seq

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
