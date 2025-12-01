# SPDX-License-Identifier: Apache-2.0
"""
Expert parallelism load balancer (EPLB) for vLLM.

This module implements the core rearrangement algorithm.

The rearrangement algorithm is adapted from
[DeepSeek EPLB](https://github.com/deepseek-ai/eplb).

Please find at [#12](https://github.com/deepseek-ai/EPLB/issues/12) an example
on how the EPLB algorithm works.
"""

# EVOLVE-BLOCK-START

import torch
import numpy as np
import heapq


def balanced_packing(weight: torch.Tensor,
                     num_packs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack n weighted objects to m packs, such that each bin contains exactly
    n/m objects and the weights of all packs are as balanced as possible.

    Parameters:
        weight: [X, n], the weight of each item
        num_packs: number of packs

    Returns:
        pack_index: [X, n], the pack index of each item
        rank_in_pack: [X, n], the rank of the item in the pack
    """
    num_layers, num_groups = weight.shape
    assert num_groups % num_packs == 0
    groups_per_pack = num_groups // num_packs

    # Fast paths
    if num_packs == 1:
        pack_index = torch.zeros_like(weight, dtype=torch.int64, device=weight.device)
        rank_in_pack = torch.arange(num_groups, dtype=torch.int64, device=weight.device).expand(num_layers, -1)
        return pack_index, rank_in_pack

    if groups_per_pack == 1:
        pack_index = torch.arange(weight.size(-1),
                                  dtype=torch.int64,
                                  device=weight.device).expand(weight.shape)
        rank_in_pack = torch.zeros_like(weight, dtype=torch.int64)
        return pack_index, rank_in_pack

    # Vectorized approximate balanced packing via sort + serpentine interleaving
    indices = weight.float().argsort(dim=-1, descending=True)  # [X, n] sorted heavy->light

    m = num_packs
    gpp = groups_per_pack
    device = weight.device
    dtype = torch.int64

    # Build serpentine pattern of pack ids for the sorted sequence
    rows = torch.arange(m, device=device, dtype=dtype)              # pack ids 0..m-1
    cols = torch.arange(gpp, device=device, dtype=dtype)            # rank 0..gpp-1 within pack
    base_rows = rows.unsqueeze(0).expand(gpp, m)                    # [gpp, m]
    if m > 1:
        flip_rows = rows.flip(0).unsqueeze(0).expand(gpp, m)        # [gpp, m]
        flip_mask = (cols % 2 == 1).unsqueeze(1).expand(gpp, m)     # [gpp, m]
        rows_zigzag = torch.where(flip_mask, flip_rows, base_rows)  # [gpp, m]
    else:
        rows_zigzag = base_rows

    # Flatten to length n = m * gpp
    pack_by_sorted = rows_zigzag.reshape(-1)                        # [n]
    rank_by_sorted = cols.repeat_interleave(m)                      # [n]

    # Scatter back to original item positions using per-layer sorted indices
    pack_index = torch.empty_like(weight, dtype=dtype)
    rank_in_pack = torch.empty_like(weight, dtype=dtype)
    pack_index.scatter_(1, indices, pack_by_sorted.view(1, -1).expand(num_layers, -1))
    rank_in_pack.scatter_(1, indices, rank_by_sorted.view(1, -1).expand(num_layers, -1))
    return pack_index, rank_in_pack


def replicate_experts(
        weight: torch.Tensor,
        num_phy: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replicate `num_log` experts to `num_phy` replicas, such that the maximum
    load of all replicas is minimized.

    Parameters:
        weight: [X, num_log]
        num_phy: total number of experts after replication

    Returns:
        phy2log: [X, num_phy], logical expert id of each physical expert
        rank: [X, num_phy], the replica rank
        logcnt: [X, num_log], number of replicas for each logical expert
    """
    n, num_log = weight.shape
    num_redundant = num_phy - num_log
    assert num_redundant >= 0
    device = weight.device

    # Fast-path: no redundancy
    if num_redundant == 0:
        base = torch.arange(num_log, dtype=torch.int64, device=device).view(1, -1).expand(n, -1)
        rank0 = torch.zeros(n, num_log, dtype=torch.int64, device=device)
        logcnt0 = torch.ones(n, num_log, dtype=torch.int64, device=device)
        return base, rank0, logcnt0

    # Initialize mappings
    phy2log = torch.empty(n, num_phy, dtype=torch.int64, device=device)
    base = torch.arange(num_log, dtype=torch.int64, device=device).view(1, -1).expand(n, -1)
    phy2log[:, :num_log] = base
    rank = torch.zeros(n, num_phy, dtype=torch.int64, device=device)
    logcnt = torch.ones(n, num_log, dtype=torch.int64, device=device)
    arangen = torch.arange(n, dtype=torch.int64, device=device)

    # Greedy replication by current average load
    for i in range(num_log, num_phy):
        redundant_indices = (weight / logcnt).max(dim=-1).indices
        phy2log[:, i] = redundant_indices
        rank[:, i] = logcnt[arangen, redundant_indices]
        logcnt[arangen, redundant_indices] += 1
    return phy2log, rank, logcnt


def rebalance_experts_hierarchical(
    weight: torch.Tensor,
    num_physical_experts: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
):
    """
    Parameters:
        weight: [num_moe_layers, num_logical_experts]
        num_physical_experts: number of physical experts after replication
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network
        (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

    Returns:
        physical_to_logical_map: [num_moe_layers, num_physical_experts]
        logical_to_physical_map: [num_moe_layers, num_logical_experts, X]
        logical_count: [num_moe_layers, num_logical_experts]
    """
    num_layers, num_logical_experts = weight.shape
    assert num_logical_experts % num_groups == 0
    group_size = num_logical_experts // num_groups
    assert num_groups % num_nodes == 0
    groups_per_node = num_groups // num_nodes
    assert num_gpus % num_nodes == 0
    assert num_physical_experts % num_gpus == 0
    phy_experts_per_gpu = num_physical_experts // num_gpus

    def inverse(perm: torch.Tensor) -> torch.Tensor:
        inv = torch.empty_like(perm)
        inv.scatter_(
            1,
            perm,
            torch.arange(perm.size(1), dtype=torch.int64,
                         device=perm.device).expand(perm.shape),
        )
        return inv

    # Step 1: pack groups to nodes
    tokens_per_group = weight.unflatten(-1, (num_groups, group_size)).sum(-1)
    group_pack_index, group_rank_in_pack = balanced_packing(
        tokens_per_group, num_nodes)
    log2mlog = (((group_pack_index * groups_per_node + group_rank_in_pack) *
                 group_size).unsqueeze(-1) +
                torch.arange(group_size,
                             dtype=torch.int64,
                             device=group_pack_index.device)).flatten(-2)
    mlog2log = inverse(log2mlog)

    # Step 2: construct redundant experts within nodes
    # [num_layers * num_nodes, num_logical_experts // num_nodes]
    tokens_per_mlog = weight.gather(-1, mlog2log).view(
        -1, num_logical_experts // num_nodes)
    phy2mlog, phyrank, mlogcnt = replicate_experts(
        tokens_per_mlog, num_physical_experts // num_nodes)

    # Step 3: pack physical_experts to GPUs
    # [num_layers * num_nodes, num_physical_experts // num_nodes]
    tokens_per_phy = (tokens_per_mlog / mlogcnt).gather(-1, phy2mlog)
    pack_index, rank_in_pack = balanced_packing(tokens_per_phy,
                                                num_gpus // num_nodes)
    phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
    pphy2phy = inverse(phy2pphy)

    pphy2mlog = phy2mlog.gather(
        -1, pphy2phy)  # [num_layers * num_nodes, num_log_per_nodes]
    pphy2mlog = (pphy2mlog.view(num_layers, num_nodes, -1) + torch.arange(
        0,
        num_logical_experts,
        num_logical_experts // num_nodes,
        device=group_pack_index.device,
    ).view(1, -1, 1)).flatten(-2)
    pphy2log = mlog2log.gather(-1, pphy2mlog)
    pphyrank = phyrank.gather(-1, pphy2phy).view(num_layers, -1)
    logcnt = mlogcnt.view(num_layers, -1).gather(-1, log2mlog)
    return pphy2log, pphyrank, logcnt


def rebalance_experts(
    weight: torch.Tensor,
    num_replicas: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Entry point for expert-parallelism load balancer with per-layer
    replica-count optimization via binary search and greedy best-fit placement.

    This implements:
    - Binary-search for the minimal per-replica max load T s.t.
      sum_i max(1, ceil(w_i / T)) <= num_replicas.
    - Expand replicas with per-replica loads w_i / r_i.
    - Greedy BFD placement of replicas onto GPUs (equal capacity bins)
      using a min-heap of current GPU loads. Heavy replicas are processed
      first; for large P we use numpy.argpartition to get the heavy
      ordering efficiently.
    """
    # Validate divisibility for packing onto GPUs
    assert num_gpus > 0 and num_replicas % num_gpus == 0
    phy_per_gpu = num_replicas // num_gpus

    num_layers, num_logical_experts = weight.shape
    # Work on CPU float for consistency/speed
    weight = weight.float().cpu()

    # Outputs
    phy2log = torch.empty(num_layers, num_replicas, dtype=torch.int64)
    phyrank = torch.empty(num_layers, num_replicas, dtype=torch.int64)
    logcnt = torch.empty(num_layers, num_logical_experts, dtype=torch.int64)

    # Helper: compute replica counts for one layer via binary search
    def compute_replica_counts(w: np.ndarray, P: int) -> np.ndarray:
        L = w.shape[0]
        # Ensure at least one replica per logical expert
        if np.all(w <= 0):
            # Distribute evenly when no signal: start with ones
            r = np.ones(L, dtype=np.int64)
            extra = P - L
            if extra > 0:
                # Round-robin to keep uniformity
                # Use argpartition to pick indices in chunks to satisfy requirement
                order = np.arange(L, dtype=np.int64)
                idx = 0
                while extra > 0:
                    take = min(extra, L)
                    r[order[:take]] += 1
                    extra -= take
            return r

        # Binary search on T to find minimal feasible max per-replica load
        def need(T: float) -> int:
            # replicas_i = max(1, ceil(w_i / T))
            vals = np.ceil(w / max(T, 1e-12)).astype(np.int64)
            # set minimum 1 per expert
            vals[vals < 1] = 1
            return int(vals.sum())

        hi = float(max(w.max(), 1.0))
        lo = 0.0
        # hi is feasible: need(hi) <= P (since all positives -> at least 1, sum==L <= P)
        for _ in range(40):
            mid = (lo + hi) * 0.5
            # Guard against zero mid
            if mid <= 1e-12:
                mid = 1e-12
            if need(mid) <= P:
                hi = mid
            else:
                lo = mid
        T = max(hi, 1e-12)
        r = np.ceil(w / T).astype(np.int64)
        r[r < 1] = 1
        total = int(r.sum())
        # Adjust to match exactly P
        if total > P:
            # Reduce from those with smallest w/r first (lowest avg)
            # continue until sum == P
            while total > P:
                candidates = np.where(r > 1)[0]
                if candidates.size == 0:
                    break
                avg = np.full_like(w, np.inf, dtype=np.float64)
                avg[candidates] = w[candidates] / r[candidates]
                j = int(np.argmin(avg))
                r[j] -= 1
                total -= 1
        elif total < P:
            # Add to those with largest w/r to reduce max
            while total < P:
                j = int(np.argmax(w / r))
                r[j] += 1
                total += 1
        return r

    # Process each layer independently
    for layer in range(num_layers):
        w_row = weight[layer].numpy().astype(np.float64, copy=False)
        N = int(num_logical_experts)
        P = int(num_replicas)

        # Compute replica counts
        r = compute_replica_counts(w_row, P)
        # Save counts
        logcnt[layer] = torch.from_numpy(r)

        # Expand to replicas
        # Preallocate arrays for speed
        rep_log = np.empty(P, dtype=np.int64)
        rep_rank = np.empty(P, dtype=np.int64)
        rep_load = np.empty(P, dtype=np.float64)
        pos = 0
        for i in range(N):
            ci = int(r[i])
            if ci <= 0:
                continue
            rep_log[pos:pos + ci] = i
            rep_rank[pos:pos + ci] = np.arange(ci, dtype=np.int64)
            per_rep = float(w_row[i]) / float(ci) if ci > 0 else 0.0
            rep_load[pos:pos + ci] = per_rep
            pos += ci
        # Sanity guard
        if pos != P:
            # If due to numerical issues, fill remaining with the lightest experts
            # but keep ranks bounded
            remain = P - pos
            if remain > 0:
                # pick smallest load experts
                order_small = np.argsort(w_row)
                idx = 0
                while remain > 0 and idx < N:
                    i = int(order_small[idx])
                    rep_log[pos] = i
                    rep_rank[pos] = min(int(r[i]), int(1e9))
                    rep_load[pos] = 0.0
                    r[i] += 1
                    pos += 1
                    remain -= 1
                    idx += 1
                logcnt[layer] = torch.from_numpy(r)

        # Best-Fit-Decreasing placement onto GPUs with equal capacity
        G = int(num_gpus)
        cap = int(phy_per_gpu)

        Pn = int(rep_load.shape[0])
        # Ordering: for small P, full sort; for large P, argpartition heavy subset
        if Pn <= 4096:
            order = np.argsort(-rep_load, kind='mergesort')
        else:
            K = min(Pn, 4096)
            topk_idx = np.argpartition(-rep_load, K - 1)[:K]
            topk_sorted = topk_idx[np.argsort(-rep_load[topk_idx])]
            mask = np.zeros(Pn, dtype=bool)
            mask[topk_sorted] = True
            rest_idx = np.nonzero(~mask)[0]
            rest_sorted = rest_idx[np.argsort(-rep_load[rest_idx])]
            order = np.concatenate([topk_sorted, rest_sorted], axis=0)

        # Min-heap of (current_load, gpu_index); only GPUs with remaining capacity are present
        heap = [(0.0, g) for g in range(G)]
        heapq.heapify(heap)
        gpu_counts = np.zeros(G, dtype=np.int64)
        gpu_pos = np.zeros(G, dtype=np.int64)  # rank in GPU
        # Physical mapping arrays
        row_phy2log = np.empty(P, dtype=np.int64)
        row_phyrank = np.empty(P, dtype=np.int64)

        for idx in order:
            # pop an eligible GPU
            while heap and gpu_counts[heap[0][1]] >= cap:
                heapq.heappop(heap)
            if not heap:
                # All GPUs full (should not happen), place arbitrarily
                g = int(np.argmin(gpu_counts))
                cur_load = 0.0
            else:
                cur_load, g = heapq.heappop(heap)
            # Determine physical index for this replica
            ppos = int(g * cap + gpu_pos[g])
            # Assign mapping
            row_phy2log[ppos] = rep_log[idx]
            row_phyrank[ppos] = rep_rank[idx]
            # Update GPU stats
            gpu_pos[g] += 1
            gpu_counts[g] += 1
            new_load = cur_load + float(rep_load[idx])
            # Push back if still has capacity
            if gpu_counts[g] < cap:
                heapq.heappush(heap, (new_load, g))

        # Save to tensors
        phy2log[layer] = torch.from_numpy(row_phy2log)
        phyrank[layer] = torch.from_numpy(row_phyrank)

    # Build logical->physical map
    num_redundant_experts = num_replicas - num_logical_experts
    maxlogcnt = num_redundant_experts + 1
    log2phy: torch.Tensor = torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
    )
    # Scatter physical indices into [layer, logical, rank] positions
    # Ensure ranks are within [0, maxlogcnt-1]; our construction guarantees r_i <= maxlogcnt
    scatter_index = phy2log * maxlogcnt + phyrank
    log2phy.view(num_layers, -1).scatter_(
        -1,
        scatter_index,
        torch.arange(num_replicas, dtype=torch.int64).expand(num_layers, -1),
    )
    return phy2log, log2phy, logcnt


# EVOLVE-BLOCK-END

__all__ = ["rebalance_experts"]

