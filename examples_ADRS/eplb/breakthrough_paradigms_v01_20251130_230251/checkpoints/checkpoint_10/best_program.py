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
    num_layers, n = weight.shape
    assert n % num_packs == 0
    groups_per_pack = n // num_packs

    device = weight.device
    if groups_per_pack == 1:
        pack_index = torch.arange(n, dtype=torch.int64, device=device).expand(num_layers, n)
        rank_in_pack = torch.zeros_like(pack_index, dtype=torch.int64)
        return pack_index, rank_in_pack

    # Precompute a deterministic zigzag assignment pattern independent of weights.
    # Vectorized construction: build a [num_packs, groups_per_pack] matrix whose columns
    # alternate between ascending and descending pack indices, then flatten column-major.
    cols = torch.arange(groups_per_pack, dtype=torch.int64, device=device)
    even = (cols % 2 == 0)
    asc = torch.arange(num_packs, dtype=torch.int64, device=device).view(-1, 1).expand(num_packs, groups_per_pack)
    desc = torch.flip(asc, dims=[0])
    perm_mat = torch.where(even.unsqueeze(0), asc, desc)
    pack_seq = perm_mat.t().reshape(-1)

    # Rank within pack equals the column index where the item is placed.
    rank_seq = torch.repeat_interleave(cols, repeats=num_packs)

    # Sort weights per layer and scatter pack and rank according to the pattern.
    indices = weight.float().argsort(dim=-1, descending=True)
    rows = torch.arange(num_layers, dtype=torch.int64, device=device).unsqueeze(1).expand(num_layers, n)
    pack_index = torch.full((num_layers, n), -1, dtype=torch.int64, device=device)
    rank_in_pack = torch.full((num_layers, n), -1, dtype=torch.int64, device=device)

    pack_index[rows, indices] = pack_seq.unsqueeze(0).expand(num_layers, n)
    rank_in_pack[rows, indices] = rank_seq.unsqueeze(0).expand(num_layers, n)

    return pack_index, rank_in_pack


def replicate_experts(
        weight: torch.Tensor,
        num_phy: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replicate `num_log` experts to `num_phy` replicas, minimizing the maximum
    per-replica load via water-filling (optimal minimax with integer counts).
    """
    n, num_log = weight.shape
    assert num_phy >= num_log
    extras = num_phy - num_log
    device = weight.device

    phy2log = torch.empty(n, num_phy, dtype=torch.int64, device=device)
    rank = torch.empty(n, num_phy, dtype=torch.int64, device=device)
    logcnt = torch.empty(n, num_log, dtype=torch.int64, device=device)

    if extras == 0:
        base = torch.arange(num_log, dtype=torch.int64, device=device).unsqueeze(0).expand(n, -1)
        phy2log.copy_(base)
        rank.zero_()
        logcnt.fill_(1)
        return phy2log, rank, logcnt

    for i in range(n):
        w = weight[i].clone().float()
        w[~torch.isfinite(w)] = 0
        w = w.clamp_min(0)

        if w.max() <= 0:
            # Uniform distribution when no signal
            counts = torch.ones(num_log, dtype=torch.int64, device=device)
            if extras > 0:
                base_add = extras // num_log
                rem = extras - base_add * num_log
                if base_add > 0:
                    counts += base_add
                if rem > 0:
                    counts[:rem] += 1
        else:
            # Binary search the threshold T for counts = ceil(w/T) with sum == num_phy
            lo, hi = 0.0, float(w.max().item())
            for _ in range(24):
                mid = (lo + hi) * 0.5
                T = max(mid, 1e-8)
                c = torch.ceil(w / T).to(torch.int64).clamp_min(1)
                s = int(c.sum().item())
                if s > num_phy:
                    lo = mid
                else:
                    hi = mid
            T = max(hi, 1e-8)
            counts = torch.ceil(w / T).to(torch.int64).clamp_min(1)
            s = int(counts.sum().item())
            if s < num_phy:
                # Greedily add replicas where it reduces load the most
                delta = num_phy - s
                while delta > 0:
                    k = int(min(delta, num_log))
                    cf = counts.float()
                    gains = w / (cf * (cf + 1.0))
                    idx = torch.topk(gains, k=k, largest=True).indices
                    counts[idx] += 1
                    delta -= k
            elif s > num_phy:
                # Rare numeric case: reduce least harmful replicas
                over = s - num_phy
                if over > 0:
                    cf = counts.float()
                    mask = counts > 1
                    penalty = torch.where(mask,
                                          w / (cf - 1.0).clamp_min(1.0) - w / cf,
                                          torch.full_like(w, float('inf')))
                    idx = torch.topk(-penalty, k=over, largest=True).indices
                    counts[idx] -= 1

        logcnt[i] = counts

        ids = torch.arange(num_log, dtype=torch.int64, device=device)
        phy_row = torch.repeat_interleave(ids, counts)
        phy2log[i] = phy_row

        starts = torch.cumsum(counts, dim=0) - counts
        start_rep = torch.repeat_interleave(starts, counts)
        rank[i] = torch.arange(num_phy, dtype=torch.int64, device=device) - start_rep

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
        rows = torch.arange(perm.size(0), dtype=torch.int64, device=perm.device).unsqueeze(1).expand_as(perm)
        cols = torch.arange(perm.size(1), dtype=torch.int64, device=perm.device).unsqueeze(0).expand_as(perm)
        inv[rows, perm] = cols
        return inv

    # Step 1: pack groups to nodes
    tokens_per_group = weight.view(num_layers, num_groups, group_size).sum(-1)
    group_pack_index, group_rank_in_pack = balanced_packing(tokens_per_group, num_nodes)
    log2mlog = (((group_pack_index * groups_per_node + group_rank_in_pack) * group_size).unsqueeze(-1) +
                torch.arange(group_size, dtype=torch.int64, device=group_pack_index.device)).flatten(-2)
    mlog2log = inverse(log2mlog)

    # Step 2: construct redundant experts within nodes
    tokens_per_mlog = weight.gather(-1, mlog2log).view(-1, num_logical_experts // num_nodes)
    phy2mlog, phyrank, mlogcnt = replicate_experts(tokens_per_mlog, num_physical_experts // num_nodes)

    # Step 3: pack physical_experts to GPUs
    tokens_per_phy = (tokens_per_mlog / mlogcnt.clamp_min(1)).gather(-1, phy2mlog)
    pack_index, rank_in_pack = balanced_packing(tokens_per_phy, num_gpus // num_nodes)
    phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
    pphy2phy = inverse(phy2pphy)

    pphy2mlog = phy2mlog.gather(-1, pphy2phy)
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
    Entry point for expert-parallelism load balancer.

    Parameters:
        weight: [layers, num_logical_experts], the load statistics for all
            logical experts
        num_replicas: number of physical experts, must be a multiple of
            `num_gpus`
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network
            (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

    Returns:
        physical_to_logical_map: [layers, num_replicas], the expert index of
            each replica
        logical_to_physical_map: [layers, num_logical_experts, X], the replica
            indices for each expert
        expert_count: [layers, num_logical_experts], number of physical
            replicas for each logical expert
    """
    num_layers, num_logical_experts = weight.shape
    # Preserve existing device to avoid unnecessary host-device transfers
    weight = weight.float()
    if num_groups % num_nodes == 0:
        # use hierarchical load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, num_groups, num_nodes, num_gpus)
    else:
        # use global load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, 1, 1, num_gpus)
    num_redundant_experts = num_replicas - num_logical_experts
    maxlogcnt = num_redundant_experts + 1
    log2phy: torch.Tensor = torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=logcnt.device,
    )
    log2phy.view(num_layers, -1).scatter_(
        -1,
        phy2log * maxlogcnt + phyrank,
        torch.arange(num_replicas, dtype=torch.int64,
                     device=log2phy.device).expand(num_layers, -1),
    )
    return phy2log, log2phy, logcnt


# EVOLVE-BLOCK-END

__all__ = ["rebalance_experts"]