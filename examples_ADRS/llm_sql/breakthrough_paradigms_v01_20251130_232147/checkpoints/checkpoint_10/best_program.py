# EVOLVE-BLOCK-START

import pandas as pd
from solver import Algorithm
from typing import Tuple, List
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from collections import Counter
import networkx as nx


class Evolved(Algorithm):
    """
    GGR algorithm (reimagined using a similarity-driven, graph-based column ordering)
    """

    def __init__(self, df: pd.DataFrame = None):
        self.df = df

        self.dep_graph = None  # optional dependency constraints

        self.num_rows = 0
        self.num_cols = 0
        self.column_stats = None
        self.val_len = None
        self.row_stop = None
        self.col_stop = None
        self.base = 2000

    def find_max_group_value(self, df: pd.DataFrame, value_counts: Dict, early_stop: int = 0) -> str:
        # Legacy helper retained for compatibility; not used in the new approach
        if not value_counts:
            return None
        # Prefer values that appear frequently; no length weighting
        max_val, cnt = max(value_counts.items(), key=lambda x: x[1])
        return max_val if cnt >= early_stop else None

    def reorder_columns_for_value(self, row, value, column_names, grouped_rows_len: int = 1):
        # Legacy helper retained for compatibility; mirrors identity ordering with value-first heuristic
        cols_with_value = []
        cols_without_value = []
        for idx, col in enumerate(column_names):
            attr = col
            if not hasattr(row, attr):
                alt = col.replace(" ", "_")
                if hasattr(row, alt):
                    attr = alt
                else:
                    alt = f"_{idx}"
                    if hasattr(row, alt):
                        attr = alt
                    else:
                        attr = col
            (cols_with_value if getattr(row, attr, None) == value else cols_without_value).append(attr)
        reordered_cols = cols_with_value + cols_without_value
        return [getattr(row, c) for c in reordered_cols], cols_with_value

    def get_dependent_columns(self, col: str) -> List[str]:
        if self.dep_graph is None or not self.dep_graph.has_node(col):
            return []
        return list(nx.descendants(self.dep_graph, col))

    @lru_cache(maxsize=None)
    def get_cached_dependent_columns(self, col: str) -> List[str]:
        return self.get_dependent_columns(col)

    def fixed_reorder(self, df: pd.DataFrame, row_sort: bool = True) -> Tuple[pd.DataFrame, List[List[str]]]:
        num_rows, column_stats = self.calculate_col_stats(df, enable_index=True)
        # Rank columns by the score returned from calculate_col_stats (descending)
        reordered_columns = [col for col, _, _, _ in sorted(column_stats, key=lambda x: x[3], reverse=True)]
        reordered_df = df[reordered_columns]
        column_orderings = [reordered_columns] * num_rows
        if row_sort:
            reordered_df = reordered_df.sort_values(by=reordered_columns, axis=0)
        return reordered_df, column_orderings

    def column_recursion(self, result_df, max_value, grouped_rows, row_stop, col_stop, early_stop):
        # Legacy interface retained; not used in the new approach
        return result_df, Counter()

    def recursive_reorder(
        self,
        df: pd.DataFrame,
        value_counts: Dict,
        early_stop: int = 0,
        original_columns: List[str] = None,
        row_stop: int = 0,
        col_stop: int = 0,
    ) -> Tuple[pd.DataFrame, List[List[str]]]:
        # Legacy interface retained; fallback to fixed_reorder
        return self.fixed_reorder(df)

    def recursive_split_and_reorder(self, df: pd.DataFrame, original_columns: List[str] = None, early_stop: int = 0):
        # Legacy interface retained; fallback to fixed_reorder
        return self.fixed_reorder(df)[0]

    @lru_cache(maxsize=None)
    def calculate_length(self, value):
        if isinstance(value, bool):
            return 4**2
        if isinstance(value, (int, float)):
            return len(str(value)) ** 2
        if isinstance(value, str):
            return len(value) ** 2
        return 0

    def _compute_column_sets(self, df_sub: pd.DataFrame):
        # Precompute value sets and nunique counts for similarity calculations
        val_sets = {}
        nunique_map = {}
        for col in df_sub.columns:
            s = df_sub[col].dropna()
            val_sets[col] = set(s.tolist())
            nunique_map[col] = int(s.nunique())
        return val_sets, nunique_map

    def _build_similarity_graph(self, df_sub: pd.DataFrame, cols: List[str]) -> nx.Graph:
        # Construct a weighted graph where edge weights are Jaccard similarities of column value sets
        G = nx.Graph()
        G.add_nodes_from(cols)
        if len(cols) <= 1:
            return G

        val_sets, nunique_map = self._compute_column_sets(df_sub)

        def pair_sim(ci, cj):
            si, sj = val_sets[ci], val_sets[cj]
            if not si and not sj:
                return 0.0
            inter = len(si.intersection(sj))
            union = len(si.union(sj))
            return (inter / union) if union else 0.0

        # Parallelize pairwise similarity computation for a different strategy from the original
        pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append((cols[i], cols[j]))

        weights = {}
        if len(pairs) > 0:
            with ThreadPoolExecutor() as executor:
                future_to_pair = {executor.submit(pair_sim, a, b): (a, b) for a, b in pairs}
                for fut in future_to_pair:
                    a, b = future_to_pair[fut]
                    sim = fut.result()
                    weights[(a, b)] = sim

        for (a, b), w in weights.items():
            # Add a small tie-break bias favoring lower cardinality match
            penalty = 0.0
            if a in nunique_map and b in nunique_map:
                penalty = 1.0 / (1 + nunique_map[a] + nunique_map[b])
            G.add_edge(a, b, weight=w + 1e-9 * penalty)

        return G

    def _mst_column_order(self, df_sub: pd.DataFrame, column_stats_map: Dict[str, Tuple[int, float, float]]) -> List[str]:
        cols = list(df_sub.columns)
        if not cols:
            return cols
        # Fast path: skip graph construction for large problems to reduce runtime
        if len(cols) > 64 or len(df_sub) > 5000:
            if column_stats_map:
                return sorted(cols, key=lambda c: column_stats_map.get(c, (0, 0.0, 0.0))[2], reverse=True)
            return cols
        G = self._build_similarity_graph(df_sub, cols)
        if len(G.edges) == 0:
            # Fall back to stats-based ordering if no relationships
            if column_stats_map:
                return sorted(cols, key=lambda c: column_stats_map.get(c, (0, 0.0, 0.0))[2], reverse=True)
            return cols

        # Maximum spanning forest
        mst = nx.maximum_spanning_tree(G, weight="weight")
        _, nunique_map = self._compute_column_sets(df_sub)

        # Build adjacency with weights for deterministic DFS
        adj = {n: [] for n in mst.nodes()}
        for u, v, data in mst.edges(data=True):
            w = data.get("weight", 0.0)
            adj[u].append((v, w))
            adj[v].append((u, w))
        for n in adj:
            adj[n].sort(key=lambda x: (-x[1], nunique_map.get(x[0], 0), x[0]))

        # Root selection per component: prefer low cardinality, then higher score
        components = list(nx.connected_components(mst))
        root_candidates = []
        for comp in components:
            comp_list = list(comp)
            def score_key(c):
                stat = column_stats_map.get(c, (0, 0.0, 0.0))
                return (nunique_map.get(c, 0), -stat[2], c)
            root = min(comp_list, key=score_key)
            root_candidates.append(root)

        # Order components by their root score
        root_order = sorted(root_candidates, key=lambda c: (nunique_map.get(c, 0), -(column_stats_map.get(c, (0, 0.0, 0.0))[2]), c))

        visited = set()
        order = []

        def dfs(start):
            stack = [start]
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                order.append(node)
                # push neighbors in reverse-sorted order to visit highest-weight first
                for nb, _w in reversed(adj.get(node, [])):
                    if nb not in visited:
                        stack.append(nb)

        for root in root_order:
            if root not in visited:
                dfs(root)

        # Append any remaining isolated nodes
        for c in cols:
            if c not in visited:
                order.append(c)

        return order

    def _respect_dependencies(self, ordered_cols: List[str], dep_graph: nx.DiGraph) -> List[str]:
        if dep_graph is None or dep_graph.number_of_nodes() == 0:
            return ordered_cols
        # Use a topo order when possible and stabilize with current order
        sub_nodes = [c for c in ordered_cols if dep_graph.has_node(c)]
        if not sub_nodes:
            return ordered_cols
        subg = dep_graph.subgraph(sub_nodes).copy()
        if not nx.is_directed_acyclic_graph(subg):
            return ordered_cols
        topo = list(nx.topological_sort(subg))
        topo_pos = {c: i for i, c in enumerate(topo)}
        pos_in_current = {c: i for i, c in enumerate(ordered_cols)}
        # Stable sort by topo position first (unknowns get large index), then by current order
        large = len(ordered_cols) + 10
        return sorted(ordered_cols, key=lambda c: (topo_pos.get(c, large), pos_in_current[c]))

    def reorder(
        self,
        df: pd.DataFrame,
        early_stop: int = 0,
        row_stop: int = None,
        col_stop: int = None,
        col_merge: List[List[str]] = [],
        one_way_dep: List[Tuple[str, str]] = [],
        distinct_value_threshold: float = 0.8,
        parallel: bool = True,
    ) -> Tuple[pd.DataFrame, List[List[str]]]:
        # Prepare
        initial_df = df.copy()
        if col_merge:
            self.num_rows, self.column_stats = self.calculate_col_stats(df, enable_index=True)
            reordered_columns = [col for col, _, _, _ in self.column_stats]
            for col_to_merge in col_merge:
                final_col_order = [col for col in reordered_columns if col in col_to_merge]
                df = self.merging_columns(df, final_col_order, prepended=False)

        self.num_rows, self.column_stats = self.calculate_col_stats(df, enable_index=True)
        self.column_stats = {col: (num_groups, avg_len, score) for col, num_groups, avg_len, score in self.column_stats}

        # One way dependency statistics [optional]
        if one_way_dep is not None and len(one_way_dep) > 0:
            self.dep_graph = nx.DiGraph()
            for dep in one_way_dep:
                col1 = [col for col in df.columns if dep[0] in col]
                col2 = [col for col in df.columns if dep[1] in col]
                assert len(col1) == 1, f"Expected one column to match {dep[0]}, but got {len(col1)}"
                assert len(col2) == 1, f"Expected one column to match {dep[1]}, but got {len(col2)}"
                col1 = col1[0]
                col2 = col2[0]
                self.dep_graph.add_edge(col1, col2)
        else:
            self.dep_graph = None

        # Discard too distinct columns by threshold [optional]
        nunique_threshold = len(df) * distinct_value_threshold
        columns_to_discard = [col for col in df.columns if df[col].nunique() > nunique_threshold]
        columns_to_discard = sorted(columns_to_discard, key=lambda x: self.column_stats.get(x, (0, 0.0, 0.0))[2], reverse=True)
        columns_to_recurse = [col for col in df.columns if col not in columns_to_discard]
        df["original_index"] = range(len(df))
        discarded_columns_df = df[columns_to_discard + ["original_index"]]
        df_to_recurse = df[columns_to_recurse + ["original_index"]]
        recurse_df = df_to_recurse

        self.column_stats = {col: stats for col, stats in self.column_stats.items() if col not in columns_to_discard}
        # Avoid expensive global stack; not required for greedy per-row ordering
        self.val_len = {}

        self.row_stop = row_stop if row_stop else len(recurse_df)
        self.col_stop = col_stop if col_stop else len(recurse_df.columns.tolist())
        # logging suppressed for performance

        # Similarity-driven column ordering (different from original recursive grouping)
        core_cols = [c for c in recurse_df.columns if c != "original_index"]
        ordered_core_cols = self._mst_column_order(recurse_df[core_cols], self.column_stats)
        # Enforce dependency order if provided
        ordered_core_cols = self._respect_dependencies(ordered_core_cols, self.dep_graph)

        # Rebuild the reordered core DataFrame (preserving original_index for joining discarded columns)
        reordered_df = recurse_df[ordered_core_cols + ["original_index"]]
        assert reordered_df.shape == recurse_df.shape, f"Reordered DataFrame shape {reordered_df.shape} does not match original DataFrame shape {recurse_df.shape}"
        assert recurse_df["original_index"].is_unique, "Passed in recurse index contains duplicates!"
        assert reordered_df["original_index"].is_unique, "Reordered index contains duplicates!"

        # Merge discarded columns back
        if len(columns_to_discard) > 0:
            final_df = pd.merge(reordered_df, discarded_columns_df, on="original_index", how="left")
        else:
            final_df = reordered_df

        final_df = final_df.drop(columns=["original_index"])

        if not col_merge:
            assert (
                final_df.shape == initial_df.shape
            ), f"Final DataFrame shape {final_df.shape} does not match original DataFrame shape {initial_df.shape}"
        else:
            assert (
                final_df.shape[0] == initial_df.shape[0]
            ), f"Final DataFrame shape {final_df.shape} does not match original DataFrame shape {initial_df.shape}"
            assert (
                final_df.shape[1] == recurse_df.shape[1] + len(columns_to_discard) - 1
            ), f"Final DataFrame shape {final_df.shape} does not match original DataFrame shape {recurse_df.shape}"

        # Final deterministic row ordering
        final_df = final_df.sort_values(by=final_df.columns.to_list(), axis=0)

        # Build per-row column orderings to maximize prefix reuse with previous row (sticky prefix heuristic)
        base_order = final_df.columns.to_list()
        n_rows = len(final_df)
        if n_rows == 0:
            return final_df, []

        # Treat NaNs as mismatches for exact equality
        eq = final_df.eq(final_df.shift(1)).fillna(False)

        column_orderings: List[List[str]] = []
        prev_order = base_order
        for i in range(n_rows):
            if i == 0:
                column_orderings.append(base_order)
                continue
            mask = eq.iloc[i]
            equal_cols = [c for c in prev_order if bool(mask[c])]
            rest = [c for c in prev_order if c not in equal_cols]
            row_order = equal_cols + rest
            column_orderings.append(row_order)
            # Stickiness helps longer runs of matches across multiple rows
            prev_order = row_order

        return final_df, column_orderings

# EVOLVE-BLOCK-END