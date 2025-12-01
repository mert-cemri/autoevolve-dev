# EVOLVE-BLOCK-START
import networkx as nx
import json
import pandas as pd
import os
from typing import Dict, List
from itertools import islice

# Get the directory where this file is located
_current_dir = os.path.dirname(os.path.abspath(__file__))


def search_algorithm(src, dsts, G, num_partitions):
    # Build a filtered directed graph H_dir: remove self-loops, in-edges to src,
    # and edges without valid cost or throughput
    H_dir = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if u == v or v == src:
            continue
        c = d.get("cost", None)
        tp = d.get("throughput", 0.0)
        try:
            c_f = float(c) if c is not None else None
        except Exception:
            c_f = None
        if c_f is None or tp is None or float(tp) <= 0.0:
            continue
        H_dir.add_edge(u, v, cost=c_f, throughput=float(tp))

    bc_topology = BroadCastTopology(src, dsts, num_partitions)

    # Build an undirected graph for Steiner tree computation using monetary cost as weight
    G_und = nx.Graph()
    G_und.add_nodes_from(G.nodes())
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        c = d.get("cost", None)
        try:
            w = float(c) if c is not None else 1e6
        except Exception:
            w = 1e6
        if G_und.has_edge(u, v):
            if w < G_und[u][v].get("weight", float("inf")):
                G_und[u][v]["weight"] = w
        else:
            G_und.add_edge(u, v, weight=w)

    # Terminals for the multicast: source + all destinations
    terminals = set(dsts)
    terminals.add(src)

    # Approximate Steiner tree to bias shared upstream edges
    tree = None
    try:
        tree = nx.algorithms.approximation.steinertree.steiner_tree(G_und, terminals, weight="weight")
    except Exception:
        tree = None

    # Build a set of shareable edges (undirected) from the Steiner tree
    shareable_undir = set()
    if tree is not None:
        for a, b in tree.edges():
            shareable_undir.add(frozenset((a, b)))

    # Apply a heavy discount to Steiner edges to bias multi-path enumeration
    DISCOUNT = 0.1
    for u, v, d in H_dir.edges(data=True):
        base = d.get("cost", 1e6)
        if frozenset((u, v)) in shareable_undir:
            d["biased_cost"] = float(base) * DISCOUNT
        else:
            d["biased_cost"] = float(base)

    # Per-edge usage counter to encourage reuse on Steiner edges and mild load balancing
    used_counts: Dict = {}

    def get_used(u, v):
        return used_counts.get((u, v), 0)

    # Heuristics: zero incremental charge on reused Steiner edges; small congestion penalty
    reuse_discount_factor = 0.0
    lambda_congestion = 0.01

    # Candidates per destination
    k_candidates = max(1, min(6, num_partitions * 2))

    # Helper fallback on original graph if needed
    def fallback_path(src_, dst_):
        h_fb = G.copy()
        h_fb.remove_edges_from(list(h_fb.in_edges(src_)) + list(nx.selfloop_edges(h_fb)))

        def cost_weight(u_, v_, d_):
            c_ = d_.get("cost", None)
            try:
                return float(c_) if c_ is not None else 1e6
            except Exception:
                return 1e6

        try:
            return nx.dijkstra_path(h_fb, src_, dst_, weight=cost_weight)
        except Exception:
            return None

    # Assign partitions greedily per destination using candidate simple paths
    for dst in dsts:
        candidates = []
        if src in H_dir and dst in H_dir:
            try:
                gen = nx.shortest_simple_paths(H_dir, source=src, target=dst, weight="biased_cost")
                for path in islice(gen, k_candidates):
                    if path and len(path) >= 2:
                        candidates.append(path)
            except Exception:
                candidates = []

        if not candidates:
            try:
                p = nx.dijkstra_path(H_dir, src, dst, weight="cost")
                candidates.append(p)
            except Exception:
                p = fallback_path(src, dst)
                if p:
                    candidates.append(p)
                else:
                    # unreachable destination
                    continue

        # Greedily assign each partition to the candidate with minimal incremental cost
        for part_idx in range(num_partitions):
            best_path = None
            best_inc_cost = float("inf")

            for path in candidates:
                inc = 0.0
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    # Pull attributes from H_dir primarily, fallback to G
                    if H_dir.has_edge(u, v):
                        data = H_dir[u][v]
                        c_edge = float(data.get("cost", 1e6))
                        tp = float(data.get("throughput", 0.0))
                    else:
                        data = G[u][v]
                        c_edge = float(data.get("cost", 1e6))
                        tp = float(data.get("throughput", 0.0))
                    used = get_used(u, v)

                    # Reuse discount on Steiner edges already used
                    if frozenset((u, v)) in shareable_undir and used > 0:
                        inc += c_edge * reuse_discount_factor
                    else:
                        inc += c_edge

                    # Mild congestion penalty to diversify paths and improve parallelism
                    if tp > 0.0:
                        inc += lambda_congestion * used / tp

                if inc < best_inc_cost:
                    best_inc_cost = inc
                    best_path = path

            if best_path is None:
                best_path = candidates[0]

            # Update usage and emit edges for this partition
            for i in range(len(best_path) - 1):
                u, v = best_path[i], best_path[i + 1]
                used_counts[(u, v)] = get_used(u, v) + 1

                if G.has_edge(u, v):
                    edge_data = G[u][v]
                elif H_dir.has_edge(u, v):
                    edge_data = {
                        "cost": float(H_dir[u][v].get("cost", 1e6)),
                        "throughput": float(H_dir[u][v].get("throughput", 0.0)),
                    }
                else:
                    edge_data = {"cost": 1e6, "throughput": 0.0}

                bc_topology.append_dst_partition_path(dst, part_idx, [u, v, edge_data])

    return bc_topology


class SingleDstPath(Dict):
    partition: int
    edges: List[List]  # [[src, dst, edge data]]


class BroadCastTopology:
    def __init__(self, src: str, dsts: List[str], num_partitions: int = 4, paths: Dict[str, SingleDstPath] = None):
        self.src = src  # single str
        self.dsts = dsts  # list of strs
        self.num_partitions = num_partitions

        # dict(dst) --> dict(partition) --> list(nx.edges)
        # example: {dst1: {partition1: [src->node1, node1->dst1], partition 2: [src->dst1]}}
        if paths is not None:
            self.paths = paths
            self.set_graph()
        else:
            self.paths = {dst: {str(i): None for i in range(num_partitions)} for dst in dsts}

    def get_paths(self):
        return self.paths

    def set_num_partitions(self, num_partitions: int):
        self.num_partitions = num_partitions

    def set_dst_partition_paths(self, dst: str, partition: int, paths: List[List]):
        """
        Set paths for partition = partition to reach dst
        """
        partition = str(partition)
        self.paths[dst][partition] = paths

    def append_dst_partition_path(self, dst: str, partition: int, path: List):
        """
        Append path for partition = partition to reach dst
        """
        partition = str(partition)
        if self.paths[dst][partition] is None:
            self.paths[dst][partition] = []
        self.paths[dst][partition].append(path)

def make_nx_graph(cost_path=None, throughput_path=None, num_vms=1):
    """
    Default graph with capacity constraints and cost info
    nodes: regions, edges: links
    per edge:
        throughput: max tput achievable (gbps)
        cost: $/GB
        flow: actual flow (gbps), must be < throughput, default = 0
    """
    if cost_path is None:
        cost = pd.read_csv(os.path.join(_current_dir, "profiles", "cost.csv"))
    else:
        cost = pd.read_csv(cost_path)

    if throughput_path is None:
        throughput = pd.read_csv(os.path.join(_current_dir, "profiles", "throughput.csv"))
    else:
        throughput = pd.read_csv(throughput_path)

    G = nx.DiGraph()
    for _, row in throughput.iterrows():
        if row["src_region"] == row["dst_region"]:
            continue
        G.add_edge(row["src_region"], row["dst_region"], cost=None, throughput=num_vms * row["throughput_sent"] / 1e9)

    for _, row in cost.iterrows():
        if row["src"] in G and row["dest"] in G[row["src"]]:
            G[row["src"]][row["dest"]]["cost"] = row["cost"]

    # some pairs not in the cost grid
    no_cost_pairs = []
    for edge in G.edges.data():
        src, dst = edge[0], edge[1]
        if edge[-1]["cost"] is None:
            no_cost_pairs.append((src, dst))
    # intentionally suppress noisy printing of missing cost pairs

    return G


# EVOLVE-BLOCK-END

# Helper functions that won't be evolved
def create_broadcast_topology(src: str, dsts: List[str], num_partitions: int = 4):
    """Create a broadcast topology instance"""
    return BroadCastTopology(src, dsts, num_partitions)

def run_search_algorithm(src: str, dsts: List[str], G, num_partitions: int):
    """Run the search algorithm and return the topology"""
    return search_algorithm(src, dsts, G, num_partitions)
