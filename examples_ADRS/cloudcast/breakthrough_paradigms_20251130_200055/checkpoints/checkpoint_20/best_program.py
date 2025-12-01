# EVOLVE-BLOCK-START
import networkx as nx
from networkx.algorithms.approximation.steinertree import steiner_tree
import json
import pandas as pd
import os
from typing import Dict, List

# Get the directory where this file is located
_current_dir = os.path.dirname(os.path.abspath(__file__))


def search_algorithm(src, dsts, G, num_partitions):
    # Build a usable directed graph H for weighted shortest paths (filter invalid edges)
    H = nx.DiGraph()
    costs, tps = [], []
    for u, v, d in G.edges(data=True):
        c = d.get("cost", None)
        tp = d.get("throughput", 0.0)
        try:
            c_float = float(c) if c is not None else None
        except Exception:
            c_float = None
        if c_float is None or tp is None or tp <= 0.0:
            continue
        H.add_edge(u, v, cost=c_float, throughput=float(tp))
        costs.append(c_float)
        tps.append(float(tp))
    # Compute a dynamic trade-off to slightly penalize slow links while keeping cost primary
    if costs and tps:
        avg_c = sum(costs) / len(costs)
        avg_t = sum(tps) / len(tps)
        alpha = 0.2 * avg_c * avg_t  # so alpha/avg_t ~= 0.2*avg_c
    else:
        alpha = 0.0
    for u, v, d in H.edges(data=True):
        tp = max(d.get("throughput", 0.0), 1e-9)
        d["weight"] = d.get("cost", 1e9) + (alpha / tp)

    # Construct an undirected graph for Steiner tree using cost as weight
    G_und = nx.Graph()
    for u, v, d in G.edges(data=True):
        c = d.get("cost", None)
        tp = d.get("throughput", 0.0)
        try:
            c_float = float(c) if c is not None else None
        except Exception:
            c_float = None
        # Only include edges that have valid numeric cost and usable throughput
        if c_float is None or tp is None or tp <= 0.0:
            continue
        # Combined metric: prioritize low cost and avoid very slow links
        w = c_float + (alpha / max(float(tp), 1e-9))
        if G_und.has_edge(u, v):
            # Keep the cheapest weight if multiple directed edges map to same undirected
            if w < G_und[u][v].get("weight", float("inf")):
                G_und[u][v]["weight"] = w
        else:
            G_und.add_edge(u, v, weight=w)

    bc_topology = BroadCastTopology(src, dsts, num_partitions)

    # Terminals for the multicast tree
    terminals = set(dsts) | {src}
    tree = None
    if src in G_und and all(t in G_und for t in dsts):
        try:
            tree = steiner_tree(G_und, terminals, weight="weight")
        except Exception:
            tree = None

    # Helper to expand an undirected tree node-path into a valid directed path in H
    def expand_to_directed(node_path):
        if not node_path or len(node_path) < 2:
            return None
        directed_edges = []
        for i in range(len(node_path) - 1):
            u, v = node_path[i], node_path[i + 1]
            if H.has_edge(u, v):
                directed_edges.append((u, v))
            else:
                # Find a directed subpath between u and v within H
                try:
                    sub_nodes = nx.dijkstra_path(H, u, v, weight="weight")
                    for k in range(len(sub_nodes) - 1):
                        a, b = sub_nodes[k], sub_nodes[k + 1]
                        directed_edges.append((a, b))
                except Exception:
                    return None
        return directed_edges

    for dst in dsts:
        edges_dir = None
        # Prefer the shared Steiner tree path if available
        if tree is not None and src in tree and dst in tree:
            try:
                node_path = nx.shortest_path(tree, src, dst, weight="weight")
                edges_dir = expand_to_directed(node_path)
            except Exception:
                edges_dir = None

        # Fallback: direct shortest-cost path in H
        if edges_dir is None:
            try:
                node_path = nx.dijkstra_path(H, src, dst, weight="weight")
                edges_dir = [(node_path[i], node_path[i + 1]) for i in range(len(node_path) - 1)]
            except Exception:
                continue  # unreachable destination

        # Emit the same path for each partition (simulator typically expects per-partition entries)
        for j in range(bc_topology.num_partitions):
            for (u, v) in edges_dir:
                # Use original directed edge data if available; else fall back to minimal dict
                edge_data = G[u][v] if (u in G and v in G[u]) else {"cost": H[u][v].get("cost", None)}
                bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])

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
