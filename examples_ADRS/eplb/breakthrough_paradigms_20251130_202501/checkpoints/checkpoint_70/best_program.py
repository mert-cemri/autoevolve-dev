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
import torch.nn.functional as F

# Stateful EWMA forecast for next-interval load
_prev_weight: torch.Tensor | None = None
_alpha: float = 0.5


def balanced_packing(weight: torch.Tensor,
                     num_packs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack n weighted objects to m packs, such that each bin contains exactly
    n/m objects and the weights of all packs are as balanced as possible.

    This implementation uses a vectorized "zigzag" assignment on the sorted
    items to minimize variance while ensuring equal counts per pack.
    """
    num_layers, num_groups = weight.shape
    assert num_groups % num_packs == 0
    groups_per_pack = num_groups // num_packs
    device = weight.device

    if groups_per_pack == 1:
        pack_index = torch.arange(num_groups,
                                  dtype=torch.int64,
                                  device=device).expand_as(weight)
        rank_in_pack = torch.zeros_like(weight, dtype=torch.int64)
        return pack_index, rank_in_pack

    # Sort item indices by descending weight per layer
    idx = weight.argsort(dim=-1, descending=True)

    # Build zigzag pack assignment sequence of length num_groups
    m = num_packs
    base = torch.cat([
        torch.arange(m, dtype=torch.int64, device=device),
        torch.arange(m - 1, -1, -1, dtype=torch.int64, device=device),
    ])
    repeats = (num_groups + base.numel() - 1) // base.numel()
    seq = base.repeat(repeats)[:num_groups]

    # Compute rank within each pack for the zigzag sequence
    one_hot = F.one_hot(seq, num_classes=m).to(torch.int64)
    rank_seq = (one_hot.cumsum(dim=0) - 1)[torch.arange(num_groups,
                                                        device=device), seq]

    # Scatter assignments back to original order per layer
    pack_index = torch.empty_like(idx)
    rank_in_pack = torch.empty_like(idx)
    pack_index.scatter_(1, idx, seq.expand(num_layers, -1))
    rank_in_pack.scatter_(1, idx, rank_seq.expand(num_layers, -1))
    return pack_index, rank_in_pack


def replicate_experts(
        weight: torch.Tensor,
        num_phy: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replicate `num_log` experts to `num_phy` replicas, such that the maximum
    load of all replicas is minimized. Maintains an incremental effective
    load-to-replica ratio to avoid recomputing divisions each step.
    """
    n, num_log = weight.shape
    num_redundant = num_phy - num_log
    assert num_redundant >= 0
    device = weight.device
    phy2log = torch.arange(num_phy, dtype=torch.int64, device=device).repeat(n, 1)
    rank = torch.zeros(n, num_phy, dtype=torch.int64, device=device)
    logcnt = torch.ones(n, num_log, dtype=torch.int64, device=device)
    arangen = torch.arange(n, dtype=torch.int64, device=device)

    # Effective ratio weight / replicas, updated only at chosen indices
    eff = weight / logcnt.to(weight.dtype)
    for i in range(num_log, num_phy):
        redundant_indices = eff.max(dim=-1).indices
        phy2log[:, i] = redundant_indices
        rank[:, i] = logcnt[arangen, redundant_indices]
        logcnt[arangen, redundant_indices] += 1
        eff[arangen, redundant_indices] = (
            weight[arangen, redundant_indices] /
            logcnt[arangen, redundant_indices].to(weight.dtype)
        )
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
    Entry point for expert-parallelism load balancer.

    Implements:
      1) Stateful EWMA forecast of next-interval load
      2) Largest-Remainder (D'Hondt) apportionment of replicas per logical expert
      3) Vectorized zigzag replica-to-slot assignment using balanced packing
    """
    global _prev_weight, _alpha

    device = weight.device
    weight = weight.to(dtype=torch.float32)
    num_layers, num_logical_experts = weight.shape

    # 1) EWMA forecast
    if (_prev_weight is None) or (_prev_weight.shape != weight.shape):
        forecast = weight
    else:
        forecast = _alpha * weight + (1.0 - _alpha) * _prev_weight.to(
            device=device, dtype=weight.dtype
        )
    # update state
    _prev_weight = weight.detach()

    # 2) Largest-Remainder apportionment (vectorized base, per-layer remainders)
    sums = forecast.sum(dim=-1, keepdim=True)
    logcnt = torch.zeros(num_layers,
                         num_logical_experts,
                         dtype=torch.int64,
                         device=device)

    for l in range(num_layers):
        s = float(sums[l, 0].item())
        if s <= 0.0:
            # Zero-sum fallback: uniform split
            base = torch.full((num_logical_experts,),
                              fill_value=(num_replicas // num_logical_experts),
                              dtype=torch.int64,
                              device=device)
            rem = num_replicas % num_logical_experts
            if rem > 0:
                base[:rem] += 1
            logcnt[l] = base
            continue

        row = forecast[l]
        desired = row / s * float(num_replicas)
        base = torch.floor(desired).to(torch.int64)
        remain = int(num_replicas - int(base.sum().item()))
        if remain > 0:
            rema = desired - base.to(desired.dtype)
            idx = torch.argsort(rema, descending=True)[:remain]
            base[idx] += 1
        logcnt[l] = base

    # Ensure total replicas per layer equals num_replicas
    # (safety clamp in rare numerical corner cases)
    totals = logcnt.sum(dim=-1)
    for l in range(num_layers):
        diff = int(num_replicas - int(totals[l].item()))
        if diff == 0:
            continue
        if diff > 0:
            # Add missing to largest forecast indices
            idx = torch.argsort(forecast[l], descending=True)[:diff]
            logcnt[l, idx] += 1
        else:
            # Remove extras from smallest-forecast indices with count>0
            candidates = torch.argsort(forecast[l], descending=False)
            for j in candidates.tolist():
                if diff == 0:
                    break
                if logcnt[l, j] > 0:
                    dec = min(int(logcnt[l, j].item()), -diff)
                    logcnt[l, j] -= dec
                    diff += dec

    # 3) Vectorized replica-to-slot assignment via zigzag balanced packing
    # Build flattened per-replica expert ids for all layers
    L, E = num_layers, num_logical_experts
    counts_flat = logcnt.reshape(-1)

    if num_replicas == 0:
        phy2log = torch.empty(L, 0, dtype=torch.int64, device=device)
        phyrank = torch.empty_like(phy2log)
    else:
        ids_flat = torch.repeat_interleave(
            torch.arange(L * E, device=device, dtype=torch.int64), counts_flat
        )
        rep_layers = torch.div(ids_flat, E, rounding_mode='floor')
        rep_logs_flat = ids_flat % E

        # Unit loads per replica
        idx_flat = rep_layers * E + rep_logs_flat
        unit_loads_flat = forecast.reshape(-1)[idx_flat] / torch.clamp(
            logcnt.reshape(-1).to(forecast.dtype)[idx_flat], min=1.0
        )
        rep_loads = unit_loads_flat.view(L, num_replicas)

        # Pack across GPUs: spread heavy replicas zigzag over GPU groups and slots
        packs_cnt = num_gpus if (num_gpus > 0 and num_replicas % num_gpus == 0) else 1
        pack_index, rank_in_pack = balanced_packing(rep_loads, packs_cnt)
        phy_per_gpu = num_replicas // packs_cnt
        slot_ids = pack_index * phy_per_gpu + rank_in_pack  # [L, R]

        # Compute replica rank within its logical expert (0..count-1) without Python loops
        starts = torch.cumsum(
            torch.nn.functional.pad(counts_flat[:-1], (1, 0), value=0), dim=0
        )
        local_rank_flat = (
            torch.arange(L * num_replicas, device=device, dtype=torch.int64)
            - torch.repeat_interleave(starts, counts_flat)
        )
        local_rank = local_rank_flat.view(L, num_replicas)

        # Scatter to physical slots
        phy2log = torch.full((L, num_replicas), -1, dtype=torch.int64, device=device)
        phyrank = torch.full_like(phy2log, -1)
        phy2log.scatter_(1, slot_ids, rep_logs_flat.view(L, num_replicas))
        phyrank.scatter_(1, slot_ids, local_rank)

    # logical->physical map with tight third-dimension
    maxlogcnt = int(max(1, int(logcnt.max().item()))) if logcnt.numel() > 0 else 1
    log2phy: torch.Tensor = torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=device,
    )
    log2phy.view(num_layers, -1).scatter_(
        -1,
        phy2log * maxlogcnt + phyrank,
        torch.arange(num_replicas, dtype=torch.int64, device=device).expand(num_layers, -1),
    )
    return phy2log, log2phy, logcnt


# EVOLVE-BLOCK-END

__all__ = ["rebalance_experts"]

