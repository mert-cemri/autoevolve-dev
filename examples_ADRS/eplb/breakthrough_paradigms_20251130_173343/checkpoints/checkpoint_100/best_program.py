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
    Vectorized expert-parallelism load balancer.

    Breakthroughs implemented:
    - Fully batched per-layer minimax replica-count search via vectorized binary search.
    - Exact-seat apportionment using largest-remainder rounding in one pass.
    - Replica expansion and packing onto GPUs using tensor broadcasting and torch.searchsorted.
    - GPU placement via balanced_packing in a single batched call (no Python loops).
    - Uses torch.topk/args to stay within optimized kernels.

    Returns:
        phy2log: [layers, num_replicas]
        log2phy: [layers, num_logical_experts, maxlogcnt]
        logcnt:  [layers, num_logical_experts]
    """
    # Validate divisibility for packing onto GPUs
    assert num_gpus > 0 and num_replicas % num_gpus == 0
    phy_per_gpu = num_replicas // num_gpus

    # Inputs on CPU
    weight = weight.float().cpu()
    num_layers, num_logical_experts = weight.shape
    # At least one physical per logical expert
    assert num_replicas >= num_logical_experts

    L, N, P = num_layers, num_logical_experts, num_replicas
    device = weight.device
    one = torch.ones_like(weight)

    # Vectorized binary search per layer for minimax threshold T
    maxw = weight.max(dim=1).values  # [L]
    all_zero = maxw <= 0
    # hi must be feasible (need(T) <= P); for zero layers use 1.0
    hi = torch.where(all_zero, torch.ones_like(maxw), torch.clamp(maxw, min=1e-6))
    lo = torch.zeros_like(hi)

    iters = 30
    for _ in range(iters):
        T = (lo + hi) * 0.5
        T_exp = T.unsqueeze(1).clamp_min(1e-12)
        x = weight / T_exp
        x = torch.maximum(x, one)
        need = torch.ceil(x).to(torch.int64).sum(dim=1)  # [L]
        need_more = need > P
        # Update bounds only for non-all-zero layers
        upd = ~all_zero
        lo = torch.where(need_more & upd, T, lo)
        hi = torch.where((~need_more) & upd, T, hi)

    # Build integer counts by largest-remainder rounding at final T
    Tfinal = hi.unsqueeze(1).clamp_min(1e-12)
    x = weight / Tfinal
    x = torch.maximum(x, one)
    floorx = torch.floor(x).to(torch.int64)  # [L,N]
    counts = floorx.clone()

    # Special-case all-zero layers: distribute evenly
    if all_zero.any():
        counts[all_zero] = 1  # start with one per logical

    # For non-zero layers, add the top-k fractional parts to reach P (k <= N)
    sumc = counts.sum(dim=1)  # [L]
    deficit = (P - sumc).clamp_min(0)  # [L]

    nz_mask = ~all_zero
    if nz_mask.any():
        frac = (x - torch.floor(x))[nz_mask]  # [M,N]
        # Tie-break deterministically by favoring smaller expert index
        idx_vec = torch.arange(N, device=device, dtype=frac.dtype)
        frac_bias = frac + 1e-12 * (frac.new_tensor(N - 1) - idx_vec)  # [M,N]
        # Use torch.topk with k=N to obtain descending order once
        _, sorted_idx = torch.topk(frac_bias, k=N, dim=1, largest=True, sorted=True)  # [M,N]
        karr = deficit[nz_mask].clamp_max(N)  # [M]
        if (karr > 0).any():
            arN = torch.arange(N, device=device).unsqueeze(0).expand(sorted_idx.size(0), N)
            ones_select = (arN < karr.unsqueeze(1)).to(torch.int64)  # [M,N] with 1 for top-k
            add_mat = torch.zeros_like(sorted_idx, dtype=torch.int64)
            add_mat.scatter_(1, sorted_idx, ones_select)
            counts[nz_mask] += add_mat

    # If P >> N and layer is all-zero, finish distribution: counts already ones
    if all_zero.any():
        extras = P - counts[all_zero].sum(dim=1)  # [Z]
        if (extras > 0).any():
            q = (extras // N).unsqueeze(1)  # [Z,1]
            r = (extras % N)                # [Z]
            counts[all_zero] += q
            if (r > 0).any():
                arN = torch.arange(N, device=device).unsqueeze(0).expand(r.numel(), N)
                add_one = (arN < r.unsqueeze(1)).to(torch.int64)  # fill first r positions
                counts[all_zero] += add_one

    # Sanity: each row sums exactly to P
    # Expand replicas: build mapping positions -> logical expert via searchsorted
    cs = counts.cumsum(dim=1)  # [L,N], inclusive
    pos = torch.arange(P, device=device, dtype=torch.int64).unsqueeze(0).expand(L, -1)  # [L,P]
    log_idx = torch.searchsorted(cs, pos, right=True)  # [L,P] expert id per replica

    # Compute rank within logical expert: rank = pos - start_index
    cs_excl = torch.zeros(L, N, dtype=torch.int64, device=device)
    cs_excl[:, 1:] = cs[:, :-1]
    start_idx = cs_excl.gather(1, log_idx)  # [L,P]
    rank = (pos - start_idx).to(torch.int64)

    # Per-replica load = w_i / r_i gathered at replica positions
    per_rep = weight / counts.to(weight.dtype)  # [L,N]
    rep_load = per_rep.gather(1, log_idx)       # [L,P]

    # Pack replicas to GPUs in batch: exactly phy_per_gpu per GPU using balanced_packing
    pack_index, rank_in_pack = balanced_packing(rep_load, num_gpus)  # [L,P] each
    phy2pphy = pack_index * phy_per_gpu + rank_in_pack  # [L,P]

    # Invert to get physical order -> original replica position
    pphy2pos = torch.empty_like(phy2pphy, dtype=torch.int64)
    pphy2pos.scatter_(1, phy2pphy, torch.arange(P, dtype=torch.int64, device=device).unsqueeze(0).expand(L, -1))

    # Final mappings
    phy2log = log_idx.gather(1, pphy2pos).to(torch.int64)
    phyrank = rank.gather(1, pphy2pos).to(torch.int64)
    logcnt = counts.to(torch.int64)

    # Build logical->physical map
    num_redundant_experts = num_replicas - num_logical_experts
    maxlogcnt = num_redundant_experts + 1
    log2phy: torch.Tensor = torch.full(
        (L, N, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=device,
    )
    scatter_index = phy2log * maxlogcnt + phyrank  # [L,P]
    log2phy.view(L, -1).scatter_(
        -1,
        scatter_index,
        torch.arange(P, dtype=torch.int64, device=device).unsqueeze(0).expand(L, -1),
    )
    return phy2log, log2phy, logcnt


# EVOLVE-BLOCK-END

__all__ = ["rebalance_experts"]

