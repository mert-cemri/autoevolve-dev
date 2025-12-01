import pandas as pd
from solver import Algorithm
from typing import Tuple, List, Dict
from collections import Counter
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import networkx as nx


class Evolved(Algorithm):
    """
    GGR algorithm (alternative approach)
    """

    def __init__(self, df: pd.DataFrame = None):
        self.df = df
        self.dep_graph = None  # Optional one-way dependency graph
        self.num_rows = 0
        self.num_cols = 0
        self.column_stats = None
        self.val_len = None
        self.row_stop = None
        self.col_stop = None
        self.base = 2000

    # -----------------------------
    # Dependency support
    # -----------------------------
    def _build_dependency_graph(self, df: pd.DataFrame, one_way_dep: List[Tuple[str, str]]):
        if one_way_dep is None or len(one_way_dep) == 0:
            self.dep_graph = nx.DiGraph()
            self.dep_graph.add_nodes_from(df.columns)
            return
        self.dep_graph = nx.DiGraph()
        self.dep_graph.add_nodes_from(df.columns)
        for dep in one_way_dep:
            col1 = [col for col in df.columns if dep[0] in col]
            col2 = [col for col in df.columns if dep[1] in col]
            assert len(col1) == 1, f"Expected one column to match {dep[0]}, but got {len(col1)}"
            assert len(col2) == 1, f"Expected one column to match {dep[1]}, but got {len(col2)}"
            self.dep_graph.add_edge(col1[0], col2[0])

    def get_dependent_columns(self, col: str) -> List[str]:
        if self.dep_graph is None or not self.dep_graph.has_node(col):
            return []
        return list(nx.descendants(self.dep_graph, col))

    @lru_cache(maxsize=None)
    def get_cached_dependent_columns(self, col: str) -> List[str]:
        return self.get_dependent_columns(col)

    # -----------------------------
    # Scoring utilities
    # -----------------------------
    @lru_cache(maxsize=None)
    def calculate_length(self, value):
        if isinstance(value, bool):
            return 4**2
        if isinstance(value, (int, float)):
            return len(str(value)) ** 2
        if isinstance(value, str):
            return len(value) ** 2
        return 0

    def _prepare_value_lengths(self, df: pd.DataFrame):
        counts = Counter(df.stack())
        self.val_len = {val: self.calculate_length(val) for val in counts.keys()}

    def _global_grouping_gain(self, series: pd.Series) -> int:
        vc = series.value_counts(dropna=False)
        gain = 0
        for val, cnt in vc.items():
            length = self.val_len.get(val)
            if length is None:
                length = self.calculate_length(val)
                self.val_len[val] = length
            gain += length * max(cnt - 1, 0)
        return int(gain)

    def _compute_global_gains(self, df: pd.DataFrame, cols: List[str], parallel: bool) -> Dict[str, int]:
        if not cols:
            return {}
        if parallel and len(cols) > 1:
            gains = {}
            with ThreadPoolExecutor() as ex:
                futures = {ex.submit(self._global_grouping_gain, df[c]): c for c in cols}
                for fut in futures:
                    col = futures[fut]
                    gains[col] = fut.result()
            return gains
        else:
            return {c: self._global_grouping_gain(df[c]) for c in cols}

    # -----------------------------
    # Column ordering via dependency-aware greedy topo
    # -----------------------------
    def _dependency_aware_greedy_order(self, df: pd.DataFrame, candidate_cols: List[str], parallel: bool) -> List[str]:
        if not candidate_cols:
            return []

        # Ensure graph has all candidate columns
        if self.dep_graph is None:
            self.dep_graph = nx.DiGraph()
            self.dep_graph.add_nodes_from(candidate_cols)
        else:
            missing = [c for c in candidate_cols if c not in self.dep_graph.nodes]
            if missing:
                self.dep_graph.add_nodes_from(missing)

        # Precompute global gains
        gains = self._compute_global_gains(df, candidate_cols, parallel)

        # In-degree restricted to candidate subgraph
        subgraph = self.dep_graph.subgraph(candidate_cols).copy()
        indeg = {n: subgraph.in_degree(n) for n in subgraph.nodes}

        ordered: List[str] = []
        remaining = set(candidate_cols)

        # Column stats fallback tie-breaker
        stats_fallback = self.column_stats or {}

        while remaining:
            eligible = [n for n in remaining if indeg.get(n, 0) == 0]
            if not eligible:
                # Break cycles: pick the node with best gain among remaining
                eligible = list(remaining)

            # Sort by gain desc, then by score from stats if available, then by name for stability
            def sort_key(c):
                gain = gains.get(c, 0)
                score = stats_fallback.get(c, (0, 0, 0))[2] if c in stats_fallback else 0
                return (-gain, -score, c)

            eligible.sort(key=sort_key)
            chosen = eligible[0]
            ordered.append(chosen)
            remaining.remove(chosen)
            # Decrease indegree of successors
            for succ in list(subgraph.successors(chosen)):
                indeg[succ] = max(0, indeg.get(succ, 0) - 1)
            # Remove node from consideration
            if chosen in subgraph:
                subgraph.remove_node(chosen)

        return ordered

    # -----------------------------
    # Public API
    # -----------------------------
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
        # Keep reference to original df for shape checks
        initial_df = df.copy()

        # Optional column merging using base class helper
        if col_merge:
            self.num_rows, self.column_stats = self.calculate_col_stats(df, enable_index=True)
            reordered_columns = [col for col, _, _, _ in self.column_stats]
            for col_to_merge in col_merge:
                final_col_order = [col for col in reordered_columns if col in col_to_merge]
                if final_col_order:
                    df = self.merging_columns(df, final_col_order, prepended=False)

        # Column statistics used for thresholds and tie-breaking
        self.num_rows, col_stats_list = self.calculate_col_stats(df, enable_index=True)
        self.column_stats = {col: (num_groups, avg_len, score) for col, num_groups, avg_len, score in col_stats_list}

        # Build dependency graph (if any)
        self._build_dependency_graph(df, one_way_dep)

        # Discard highly-distinct columns
        nunique_threshold = len(df) * distinct_value_threshold
        columns_to_discard = [col for col in df.columns if df[col].nunique() > nunique_threshold]
        columns_to_discard = sorted(columns_to_discard, key=lambda x: self.column_stats.get(x, (0, 0, 0))[2], reverse=True)
        columns_to_recurse = [col for col in df.columns if col not in columns_to_discard]

        # Prepare working frames
        df = df.copy()
        df["original_index"] = range(len(df))
        discarded_columns_df = df[[*columns_to_discard, "original_index"]] if columns_to_discard else pd.DataFrame({"original_index": df["original_index"]})
        df_to_recurse = df[[*columns_to_recurse, "original_index"]]
        recurse_df = df_to_recurse.copy()

        # Prepare value length map for scoring
        self._prepare_value_lengths(recurse_df)

        # Determine dependency-aware greedy column order
        candidate_cols = [c for c in columns_to_recurse if c in recurse_df.columns]
        col_order = self._dependency_aware_greedy_order(recurse_df, candidate_cols, parallel=parallel)

        # Early stop handling: if requested and scoring low, fallback to simple stable ordering
        if early_stop > 0:
            gains = self._compute_global_gains(recurse_df, col_order, parallel=False)
            max_gain = max(gains.values(), default=0)
            if max_gain < early_stop:
                col_order = candidate_cols  # fallback to current order

        # Sort rows lexicographically by the selected columns, stable by original_index
        if col_order:
            recurse_sorted = recurse_df.sort_values(by=[*col_order, "original_index"], kind="mergesort")
        else:
            recurse_sorted = recurse_df.sort_values(by=["original_index"], kind="mergesort")

        # Merge back discarded columns
        if len(columns_to_discard) > 0:
            final_df = pd.merge(recurse_sorted, discarded_columns_df, on="original_index", how="left")
        else:
            final_df = recurse_sorted

        # Drop helper index
        assert final_df["original_index"].is_unique, "Reordered index contains duplicates!"
        final_df = final_df.drop(columns=["original_index"])

        # Shape validations to align with expectations
        if not col_merge:
            assert (
                final_df.shape == initial_df.shape
            ), f"Final DataFrame shape {final_df.shape} does not match original DataFrame shape {initial_df.shape}"
        else:
            assert (
                final_df.shape[0] == initial_df.shape[0]
            ), f"Final DataFrame shape {final_df.shape} does not match original DataFrame shape {initial_df.shape}"

        # Logging (keep similar output boundary)
        print("*" * 80)
        print(f"DF columns = {df.columns}")
        print("*" * 80)

        # Final global sort by all columns to produce the final ordering
        final_df = final_df.sort_values(by=final_df.columns.to_list(), axis=0)

        return final_df, []