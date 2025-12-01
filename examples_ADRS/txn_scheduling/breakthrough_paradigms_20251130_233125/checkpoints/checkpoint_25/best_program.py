# EVOLVE-BLOCK-START

import time
import random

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

    # Final polishing: adjacent-swap descent followed by sampled insertion improvements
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
