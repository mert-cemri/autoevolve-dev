# EVOLVE-BLOCK-START
import networkx as nx
# removed unused import
import pandas as pd
import os
from typing import Dict, List
from networkx.algorithms.approximation.steinertree import steiner_tree

# Get the directory where this file is located
_current_dir = os.path.dirname(os.path.abspath(__file__))


def search_algorithm(src, dsts, G, num_partitions):
    # Build working copy, remove self-loops
    h = G.copy()
    h.remove_edges_from(list(nx.selfloop_edges(h)))

    HIGH_COST = 1e6

    # Normalize missing attributes to keep algorithms robust
    for u, v, d in h.edges(data=True):
        if d.get("cost", None) is None:
            d["cost"] = HIGH_COST
        if d.get("throughput", None) is None:
            d["throughput"] = 0.0

    bc_topology = BroadCastTopology(src, dsts, num_partitions)

    # Step 1: Undirected graph with cost=min(bi-dir), throughput=max(bi-dir)
    U = nx.Graph()
    for u, v, d in h.edges(data=True):
        c = d.get("cost", HIGH_COST)
        tp = d.get("throughput", 0.0) or 0.0
        if U.has_edge(u, v):
            if c < U[u][v].get("cost", HIGH_COST):
                U[u][v]["cost"] = c
            if tp > U[u][v].get("throughput", 0.0):
                U[u][v]["throughput"] = tp
        else:
            U.add_edge(u, v, cost=c, throughput=tp)

    # Step 2: Approximate Steiner tree on src + dsts
    terminals = [src] + list(dsts)
    T = None
    try:
        T = steiner_tree(U, terminals=terminals, weight="cost")
        if len(T) == 0:
            T = None
    except Exception:
        T = None

    # Build set of undirected Steiner edges
    steiner_pairs = set()
    if T is not None:
        for a, b in T.edges():
            steiner_pairs.add(frozenset((a, b)))

    # Step 3: Directed subgraph restricted to Steiner edges (prefer backbone reuse)
    H_tree = nx.DiGraph()
    if steiner_pairs:
        for u, v, d in h.edges(data=True):
            if frozenset((u, v)) in steiner_pairs:
                H_tree.add_edge(u, v, **d)

    # Step 4: Discount costs on Steiner edges to bias alternates toward backbone
    H_pref = nx.DiGraph()
    for u, v, d in h.edges(data=True):
        pair = frozenset((u, v))
        discount = 0.5 if pair in steiner_pairs else 1.0
        bias_cost = (d.get("cost", HIGH_COST) or HIGH_COST) * discount
        attrs = dict(d)
        attrs["bias_cost"] = bias_cost
        H_pref.add_edge(u, v, **attrs)

    # Step 5: For each destination, generate candidate paths then map partitions
    for dst in dsts:
        candidate_paths = []

        # Primary path: try within the directed Steiner subgraph (shared backbone)
        tree_path = None
        if H_tree.has_node(src) and H_tree.has_node(dst):
            try:
                tree_path = nx.shortest_path(H_tree, src, dst, weight="cost")
            except Exception:
                tree_path = None

        # Alternates: K-shortest biased to backbone to increase parallelism
        K = max(1, min(3, num_partitions))
        try:
            gen = nx.shortest_simple_paths(H_pref, src, dst, weight="bias_cost")
            for p in gen:
                if tree_path is not None and p == tree_path:
                    continue
                candidate_paths.append(p)
                if len(candidate_paths) >= K:
                    break
        except Exception:
            pass

        # Build full set of candidates (tree + alternates) or fallback if none
        all_paths = []
        if tree_path is not None:
            all_paths.append(tree_path)
        all_paths.extend(candidate_paths)

        if not all_paths:
            try:
                all_paths = [nx.dijkstra_path(h, src, dst, weight="cost")]
            except Exception:
                continue  # unreachable

        # Score paths by bottleneck throughput (higher is better) and total cost (lower is better)
        path_info = []
        for pth in all_paths:
            edges = list(zip(pth[:-1], pth[1:]))
            if not edges or not all(G.has_edge(u, v) for u, v in edges):
                path_info.append((pth, 0.0, HIGH_COST))
                continue
            bottleneck = min((G[u][v].get("throughput", 0.0) or 0.0) for u, v in edges)
            total_cost = sum(
                (G[u][v].get("cost", HIGH_COST) if isinstance(G[u][v].get("cost"), (int, float)) else HIGH_COST)
                for u, v in edges
            )
            path_info.append((pth, bottleneck, total_cost))

        if not path_info:
            continue

        # Allocate partitions across paths proportional to throughput; break ties by lower cost
        sum_b = sum(b for _, b, _ in path_info)
        if sum_b <= 0:
            best_idx = min(range(len(path_info)), key=lambda i: path_info[i][2])
            counts = [0] * len(path_info)
            counts[best_idx] = num_partitions
        else:
            fracs = [num_partitions * (b / sum_b) for _, b, _ in path_info]
            counts = [int(x) for x in fracs]
            rem = num_partitions - sum(counts)
            order = sorted(range(len(path_info)), key=lambda i: (-(fracs[i] - counts[i]), path_info[i][2]))
            idx = 0
            while rem > 0 and order:
                counts[order[idx % len(order)]] += 1
                rem -= 1
                idx += 1

        # Build mapping from partition id to chosen path index
        part_map = []
        for i, c in enumerate(counts):
            part_map.extend([i] * c)
        if len(part_map) < num_partitions:
            # Pad with best by throughput then cost
            best_idx = max(range(len(path_info)), key=lambda i: (path_info[i][1], -path_info[i][2]))
            part_map.extend([best_idx] * (num_partitions - len(part_map)))
        part_map = part_map[:num_partitions]

        # Materialize paths into BroadCastTopology with required edge format
        for part_idx, pidx in enumerate(part_map):
            path = path_info[pidx][0]
            ok = True
            for u, v in zip(path[:-1], path[1:]):
                if G.has_edge(u, v):
                    bc_topology.append_dst_partition_path(dst, part_idx, [u, v, G[u][v]])
                else:
                    ok = False
                    break
            if not ok:
                try:
                    p2 = nx.dijkstra_path(h, src, dst, weight="cost")
                    for a, b in zip(p2[:-1], p2[1:]):
                        bc_topology.append_dst_partition_path(dst, part_idx, [a, b, G[a][b]])
                except Exception:
                    continue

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
        print(f"now the set path is: {self.paths}")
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
    print("Unable to get costs for: ", no_cost_pairs)

    return G


# EVOLVE-BLOCK-END

# Helper functions that won't be evolved
def create_broadcast_topology(src: str, dsts: List[str], num_partitions: int = 4):
    """Create a broadcast topology instance"""
    return BroadCastTopology(src, dsts, num_partitions)

def run_search_algorithm(src: str, dsts: List[str], G, num_partitions: int):
    """Run the search algorithm and return the topology"""
    return search_algorithm(src, dsts, G, num_partitions)
