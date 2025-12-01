# EVOLVE-BLOCK-START

import pandas as pd
from solver import Algorithm
from typing import Tuple, List, Dict
from functools import lru_cache
from collections import Counter
import networkx as nx


class Evolved(Algorithm):
    """
    GGR algorithm (greedy graph-guided reordering)
    """

    def __init__(self, df: pd.DataFrame = None):
        self.df = df

        self.dep_graph = None  # NOTE: optional: one-way dependency graph

        self.num_rows = 0
        self.num_cols = 0
        self.column_stats = None
        self.val_len = None
        self.row_stop = None
        self.col_stop = None
        self.base = 2000

    def find_max_group_value(self, df: pd.DataFrame, value_counts: Dict, early_stop: int = 0) -> str:
        # Fallback method kept for compatibility (not used in new approach)
        value_counts = Counter(df.stack())
        weighted_counts = {val: self.val_len[val] * (count - 1) for val, count in value_counts.items()}
        if not weighted_counts:
            return None
        max_group_val, max_weighted_count = max(weighted_counts.items(), key=lambda x: x[1])
        if max_weighted_count < early_stop:
            return None
        return max_group_val

    def reorder_columns_for_value(self, row, value, column_names, grouped_rows_len: int = 1):
        # Compatibility method (unused in new approach)
        cols_with_value = [col for col in column_names if getattr(row, col.replace(" ", "_"), None) == value]
        cols_without_value = [col for col in column_names if col not in cols_with_value]
        reordered_cols = cols_with_value + cols_without_value
        return [getattr(row, col) for col in reordered_cols], cols_with_value

    def get_dependent_columns(self, col: str) -> List[str]:
        if self.dep_graph is None or not self.dep_graph.has_node(col):
            return []
        return list(nx.descendants(self.dep_graph, col))

    @lru_cache(maxsize=None)
    def get_cached_dependent_columns(self, col: str) -> List[str]:
        return self.get_dependent_columns(col)

    def fixed_reorder(self, df: pd.DataFrame, row_sort: bool = True) -> Tuple[pd.DataFrame, List[List[str]]]:
        num_rows, column_stats = self.calculate_col_stats(df, enable_index=True)
        reordered_columns = [col for col, _, _, _ in column_stats]
        reordered_df = df[reordered_columns]

        assert reordered_df.shape == df.shape
        column_orderings = [reordered_columns] * num_rows

        if row_sort:
            reordered_df = reordered_df.sort_values(by=reordered_columns, axis=0)

        return reordered_df, column_orderings

    def column_recursion(self, result_df, max_value, grouped_rows, row_stop, col_stop, early_stop):
        # Unused in new approach; keep stub for compatibility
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
        # Unused in new approach; fall back to fixed_reorder
        return self.fixed_reorder(df)

    def recursive_split_and_reorder(self, df: pd.DataFrame, original_columns: List[str] = None, early_stop: int = 0):
        # Unused in new approach; fall back to fixed_reorder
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

    def _column_weight(self, s: pd.Series) -> float:
        counts = s.value_counts(dropna=False)
        weight = 0.0
        for val, cnt in counts.items():
            length = self.calculate_length(val)
            weight += length * max(cnt - 1, 0)
        return float(weight)

    def _build_dep_topo_blocks(self, cols: List[str]) -> List[List[str]]:
        if self.dep_graph is None:
            return [cols]
        # Build subgraph induced by cols and try topological sort. If not a DAG, return as a single block.
        sub_g = self.dep_graph.subgraph([c for c in cols if self.dep_graph.has_node(c)]).copy()
        try:
            topo = list(nx.topological_sort(sub_g))
            # Build blocks that preserve topo among nodes found; others remain separate
            topo_set = set(topo)
            in_graph = [c for c in cols if c in topo_set]
            not_in_graph = [c for c in cols if c not in topo_set]
            return [in_graph, not_in_graph] if not_in_graph else [in_graph]
        except Exception:
            return [cols]

    def _greedy_graph_guided_column_order(self, df: pd.DataFrame, base_stats: Dict[str, tuple]) -> List[str]:
        cols = [c for c in df.columns if c != "original_index"]
        if not cols:
            return ["original_index"] if "original_index" in df.columns else []

        # Precompute weights for each column
        weights = {c: self._column_weight(df[c]) for c in cols}

        # incorporate existing score (if any) as tie-breaker
        scores = {c: (weights.get(c, 0.0), base_stats.get(c, (0, 0.0, 0.0))[2]) for c in cols}

        visited = set()
        order: List[str] = []

        # If dependency graph provided, prefer roots first (no in-edges)
        dep_nodes = set([c for c in cols if self.dep_graph is not None and self.dep_graph.has_node(c)])
        roots = set()
        if dep_nodes:
            in_deg = {n: 0 for n in dep_nodes}
            for u, v in self.dep_graph.edges():
                if u in dep_nodes and v in dep_nodes:
                    in_deg[v] = in_deg.get(v, 0) + 1
            roots = {n for n, d in in_deg.items() if d == 0}

        remaining = set(cols)

        while remaining:
            # pick next seed column by max (weight, stat_score) with mild bias to dependency roots
            def key_fn(c):
                bias = 1.0 if c in roots else 0.0
                return (scores[c][0] + 0.1 * scores[c][1] + 0.01 * bias)

            seed = max(remaining, key=key_fn)
            remaining.remove(seed)
            visited.add(seed)
            order.append(seed)

            # If we have a dependency graph, append reachable unvisited descendants next, preserving topo if possible
            if self.dep_graph is not None and self.dep_graph.has_node(seed):
                # Get descendants within remaining
                descendants = [d for d in nx.descendants(self.dep_graph, seed) if d in remaining]
                if descendants:
                    # Try to honor a local topological order among descendants
                    sub = self.dep_graph.subgraph(descendants).copy()
                    try:
                        topo_desc = list(nx.topological_sort(sub))
                    except Exception:
                        # fallback to weight-driven order
                        topo_desc = sorted(descendants, key=lambda c: scores[c], reverse=True)
                    for d in topo_desc:
                        if d in remaining:
                            order.append(d)
                            visited.add(d)
                    remaining -= set(descendants)

        # Always append original_index at the end if present
        if "original_index" in df.columns:
            return order + ["original_index"]
        return order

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

        # Discard too distinct columns by threshold [optional]
        nunique_threshold = len(df) * distinct_value_threshold
        columns_to_discard = [col for col in df.columns if df[col].nunique() > nunique_threshold]
        columns_to_discard = sorted(columns_to_discard, key=lambda x: self.column_stats[x][2], reverse=True)
        columns_to_recurse = [col for col in df.columns if col not in columns_to_discard]

        df = df.copy()
        df["original_index"] = range(len(df))
        discarded_columns_df = df[columns_to_discard + ["original_index"]] if columns_to_discard else df[["original_index"]]
        df_to_recurse = df[columns_to_recurse + ["original_index"]]
        recurse_df = df_to_recurse

        # Prepare value length cache for weighting
        initial_value_counts = Counter(recurse_df.stack())
        self.val_len = {val: self.calculate_length(val) for val in initial_value_counts.keys()}

        self.row_stop = row_stop if row_stop else len(recurse_df)
        self.col_stop = col_stop if col_stop else len(recurse_df.columns.tolist())
        print("*" * 80)
        print(f"DF columns = {df.columns}")
        print("*" * 80)

        # Compute a greedy graph-guided column order
        greedy_order = self._greedy_graph_guided_column_order(recurse_df, self.column_stats)
        # Ensure we keep all columns
        greedy_order_set = set(greedy_order)
        for c in recurse_df.columns:
            if c not in greedy_order_set:
                greedy_order.append(c)

        reordered_df = recurse_df[greedy_order]

        # Assert shapes
        assert (
            reordered_df.shape == recurse_df.shape
        ), f"Reordered DataFrame shape {reordered_df.shape} does not match original DataFrame shape {recurse_df.shape}"
        assert recurse_df["original_index"].is_unique, "Passed in recurse index contains duplicates!"
        assert reordered_df["original_index"].is_unique, "Reordered index contains duplicates!"

        # Merge back discarded columns if any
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

        # Sort by the first column to get the final order (use all columns like original)
        final_df = final_df.sort_values(by=final_df.columns.to_list(), axis=0)
        return final_df, []

# EVOLVE-BLOCK-END