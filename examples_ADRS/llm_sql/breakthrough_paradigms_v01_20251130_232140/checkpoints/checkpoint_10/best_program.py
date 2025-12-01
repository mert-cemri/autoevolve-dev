# EVOLVE-BLOCK-START

import pandas as pd
from solver import Algorithm
from typing import Tuple, List
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from collections import Counter
import networkx as nx


class Evolved(Algorithm):
    """
    GGR algorithm (reimplemented using a greedy, dependency-aware ordering strategy)
    """

    def __init__(self, df: pd.DataFrame = None):
        self.df = df

        self.dep_graph = None  # NOTE: not used, for one way dependency

        self.num_rows = 0
        self.num_cols = 0
        self.column_stats = None
        self.val_len = None
        self.row_stop = None
        self.col_stop = None
        self.base = 2000

    def find_max_group_value(self, df: pd.DataFrame, value_counts: Dict, early_stop: int = 0) -> str:
        # Alternative weighting: prefer values that appear often and carry higher "length weight"
        value_counts = Counter(df.stack())
        weighted_counts = {val: self.val_len.get(val, 0) * (count - 1) for val, count in value_counts.items()}
        if not weighted_counts:
            return None
        max_group_val, max_weighted_count = max(weighted_counts.items(), key=lambda x: x[1])
        if max_weighted_count < early_stop:
            return None
        return max_group_val

    def reorder_columns_for_value(self, row, value, column_names, grouped_rows_len: int = 1):
        # Keep compatibility: place columns equal to the target value first, others later.
        cols_with_value = []
        for idx, col in enumerate(column_names):
            if hasattr(row, col) and getattr(row, col) == value:
                cols_with_value.append(col)
            elif hasattr(row, col.replace(" ", "_")) and getattr(row, col.replace(" ", "_")) == value:
                cols_with_value.append(col)
            else:
                attr_name = f"_{idx}"
                if hasattr(row, attr_name) and getattr(row, attr_name) == value:
                    cols_with_value.append(attr_name)

        if self.dep_graph is not None and grouped_rows_len > 1:
            # Experimental: include dependent columns immediately after their source
            reordered_cols = []
            for col in cols_with_value:
                dependent_cols = self.get_dependent_columns(col)

                valid_dependent_cols = []
                for idx, dep_col in enumerate(dependent_cols):
                    if hasattr(row, dep_col):
                        valid_dependent_cols.append(dep_col)
                    elif hasattr(row, dep_col.replace(" ", "_")):
                        valid_dependent_cols.append(dep_col)
                    else:
                        attr_name = f"_{idx}"
                        if hasattr(row, attr_name):
                            valid_dependent_cols.append(dep_col)

                reordered_cols.extend([col] + valid_dependent_cols)
            cols_without_value = [col for col in column_names if col not in reordered_cols]
            reordered_cols.extend(cols_without_value)
            assert len(reordered_cols) == len(
                column_names
            ), f"Reordered cols len: {len(reordered_cols)}  Original cols len: {len(column_names)}"
            return [getattr(row, col) for col in reordered_cols], cols_with_value
        else:
            cols_without_value = []
            for idx, col in enumerate(column_names):
                if hasattr(row, col) and getattr(row, col) != value:
                    cols_without_value.append(col)
                elif hasattr(row, col.replace(" ", "_")) and getattr(row, col.replace(" ", "_")) != value:
                    cols_without_value.append(col)
                else:
                    attr_name = f"_{idx}"
                    if hasattr(row, attr_name) and getattr(row, attr_name) != value:
                        cols_without_value.append(attr_name)

            reordered_cols = cols_with_value + cols_without_value
            assert len(reordered_cols) == len(
                column_names
            ), f"Reordered cols len: {len(reordered_cols)}  Original cols len: {len(column_names)}"
            return [getattr(row, col) for col in reordered_cols], cols_with_value

    def get_dependent_columns(self, col: str) -> List[str]:
        if self.dep_graph is None or not self.dep_graph.has_node(col):
            return []
        return list(nx.descendants(self.dep_graph, col))

    @lru_cache(maxsize=None)
    def get_cached_dependent_columns(self, col: str) -> List[str]:
        return self.get_dependent_columns(col)

    def fixed_reorder(self, df: pd.DataFrame, row_sort: bool = True) -> Tuple[pd.DataFrame, List[List[str]]]:
        # A simple deterministic column ordering: prioritize columns with fewer unique values,
        # then by provided score (descending), then by average length (ascending).
        num_rows, column_stats = self.calculate_col_stats(df, enable_index=True)
        # column_stats: List[Tuple[col, num_groups, avg_len, score]]
        stats_map = {c: (g, l, s) for c, g, l, s in column_stats}
        # For missing stats (e.g., 'original_index'), fall back sensibly.
        def key(c):
            g, l, s = stats_map.get(c, (df[c].nunique() if c in df.columns else 0, 0.0, 0.0))
            return (g, -s, l, c)

        reordered_columns = sorted(df.columns.tolist(), key=key)
        reordered_df = df[reordered_columns]

        assert reordered_df.shape == df.shape
        column_orderings = [reordered_columns] * num_rows

        if row_sort:
            reordered_df = reordered_df.sort_values(by=reordered_columns, axis=0)

        return reordered_df, column_orderings

    def column_recursion(self, result_df, max_value, grouped_rows, row_stop, col_stop, early_stop):
        # Deprecated path in new approach; keep structure for compatibility
        cols_settled = []
        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(self.reorder_columns_for_value, row, max_value, grouped_rows.columns.tolist(), len(grouped_rows))
                for row in grouped_rows.itertuples(index=False)
            ]
            for i, future in enumerate(as_completed(futures)):
                reordered_row, cols_settled = future.result()
                result_df.loc[i] = reordered_row

        grouped_value_counts = Counter()
        if not result_df.empty:
            grouped_result_df = result_df.groupby(result_df.columns[0])
            grouped_value_counts = Counter(grouped_rows.stack())

            for _, group in grouped_result_df:
                if group[group.columns[0]].iloc[0] != max_value:
                    continue

                dependent_cols = self.get_cached_dependent_columns(group.columns[0])
                length_of_settle_cols = len(cols_settled)

                if dependent_cols:
                    assert length_of_settle_cols >= 1, f"Dependent columns should be no less than 1, but got {length_of_settle_cols}"
                    for col in group.columns[:length_of_settle_cols]:
                        assert group[col].nunique() == 1, f"Column {col} should have nunique == 1, but got {group[col].nunique()}"
                    group_remainder = group.iloc[:, length_of_settle_cols:]
                else:
                    group_remainder = group.iloc[:, 1:]

                grouped_remainder_value_counts = Counter(group_remainder.stack())

                reordered_group_remainder, _ = self.recursive_reorder(
                    group_remainder, grouped_remainder_value_counts, early_stop=early_stop, row_stop=row_stop, col_stop=col_stop + 1
                )
                if dependent_cols:
                    group.iloc[:, length_of_settle_cols:] = reordered_group_remainder.values
                else:
                    group.iloc[:, 1:] = reordered_group_remainder.values

                result_df.update(group)
                break

        return result_df, grouped_value_counts

    def _compute_column_order(self, df: pd.DataFrame, candidate_cols: List[str]) -> List[str]:
        # Dependency-aware greedy ordering with PHC-oriented weighting.
        # 1) Respect dependency graph via topological ordering on the subgraph.
        # 2) Order remaining columns by descending PHC weight:
        #    weight(col) = sum_v max(count_v - 1, 0) * len(v)^2
        #    Tie-breakers: nunique asc, name asc.
        candidate_cols = [c for c in candidate_cols if c in df.columns]
        topo_order = []
        if self.dep_graph is not None:
            sub_nodes = [c for c in candidate_cols if self.dep_graph.has_node(c)]
            if sub_nodes:
                sub = self.dep_graph.subgraph(sub_nodes).copy()
                try:
                    topo_order = list(nx.topological_sort(sub))
                except nx.NetworkXUnfeasible:
                    topo_order = []  # Cycle: fall back to heuristic

        remaining = [c for c in candidate_cols if c not in topo_order]

        weights: Dict[str, float] = {}
        nunq: Dict[str, int] = {}
        for c in remaining:
            try:
                vc = df[c].value_counts(dropna=False)
            except Exception:
                vc = {}
            total = 0.0
            items_iter = vc.items() if hasattr(vc, "items") else vc
            for val, cnt in items_iter:
                try:
                    total += max(int(cnt) - 1, 0) * float(self.calculate_length(val))
                except Exception:
                    total += max(int(cnt) - 1, 0) * float(self.calculate_length(str(val)))
            weights[c] = total
            try:
                nunq[c] = int(df[c].nunique(dropna=False))
            except Exception:
                nunq[c] = 1_000_000

        heuristic_order = sorted(
            remaining,
            key=lambda c: (-weights.get(c, 0.0), nunq.get(c, 0), c),
        )
        return topo_order + heuristic_order

    def recursive_reorder(
        self,
        df: pd.DataFrame,
        value_counts: Dict,
        early_stop: int = 0,
        original_columns: List[str] = None,
        row_stop: int = 0,
        col_stop: int = 0,
    ) -> Tuple[pd.DataFrame, List[List[str]]]:
        # Greedy, non-recursive reordering: compute a single global column order and sort rows accordingly.
        if df.empty or len(df.columns) == 0 or len(df) == 0:
            return df, []

        # Identify sortable columns (keep original_index at the end if present)
        cols = df.columns.tolist()
        has_index = "original_index" in cols
        candidate_cols = [c for c in cols if c != "original_index"]

        # Early stop behavior: if set, just apply fixed_reorder (simple heuristic)
        if (self.row_stop is not None and row_stop >= self.row_stop) or (self.col_stop is not None and col_stop >= self.col_stop):
            return self.fixed_reorder(df)

        if original_columns is None:
            original_columns = candidate_cols

        order = self._compute_column_order(df, candidate_cols)
        final_order = order + (["original_index"] if has_index else [])

        # Row-wise sort using the computed order
        reordered_df = df[final_order].sort_values(by=final_order, axis=0)

        # Keep column names stable
        if has_index:
            reordered_df = reordered_df[order + ["original_index"]]
        else:
            reordered_df = reordered_df[order]

        return reordered_df, []

    def recursive_split_and_reorder(self, df: pd.DataFrame, original_columns: List[str] = None, early_stop: int = 0):
        """
        Chunk-based reordering: compute a global column order, then sort chunks to reduce memory footprint.
        """
        cols = df.columns.tolist()
        has_index = "original_index" in cols
        candidate_cols = [c for c in cols if c != "original_index"]
        order = self._compute_column_order(df, candidate_cols)
        sort_by = order + (["original_index"] if has_index else [])

        # If small enough, sort once
        if len(df) <= self.base:
            out = df[sort_by].sort_values(by=sort_by, axis=0)
            return out[order + (["original_index"] if has_index else [])]

        # Chunked processing
        chunks = []
        for start in range(0, len(df), self.base):
            chunk = df.iloc[start : start + self.base]
            chunk_sorted = chunk[sort_by].sort_values(by=sort_by, axis=0)
            chunks.append(chunk_sorted)
        merged = pd.concat(chunks, axis=0, ignore_index=True)
        # Final global sort to ensure consistent ordering across boundaries
        merged = merged.sort_values(by=sort_by, axis=0).reset_index(drop=True)
        return merged[order + (["original_index"] if has_index else [])]

    @lru_cache(maxsize=None)
    def calculate_length(self, value):
        if isinstance(value, bool):
            return 4**2
        if isinstance(value, (int, float)):
            return len(str(value)) ** 2
        if isinstance(value, str):
            return len(value) ** 2
        return 0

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
        columns_to_discard = sorted(columns_to_discard, key=lambda x: self.column_stats.get(x, (0, 0.0, 0.0))[2], reverse=True)
        columns_to_recurse = [col for col in df.columns if col not in columns_to_discard]
        df["original_index"] = range(len(df))
        discarded_columns_df = df[columns_to_discard + ["original_index"]]
        df_to_recurse = df[columns_to_recurse + ["original_index"]]
        recurse_df = df_to_recurse

        # Limit stats to non-discarded columns
        self.column_stats = {col: stats for col, stats in self.column_stats.items() if col not in columns_to_discard}
        initial_value_counts = None
        self.val_len = None

        self.row_stop = row_stop if row_stop else len(recurse_df)
        self.col_stop = col_stop if col_stop else len(recurse_df.columns.tolist())
        # logging suppressed for performance

        # Establish a baseline deterministic order before greedy pass (avoid extra row sorting for speed)
        recurse_df, _ = self.fixed_reorder(recurse_df, row_sort=False)

        # Greedy reordering with chunked processing
        self.num_cols = len(recurse_df.columns)
        if parallel:
            reordered_df = self.recursive_split_and_reorder(recurse_df, original_columns=columns_to_recurse, early_stop=early_stop)
        else:
            reordered_df, _ = self.recursive_reorder(
                recurse_df,
                initial_value_counts,
                early_stop=early_stop,
            )

        assert (
            reordered_df.shape == recurse_df.shape
        ), f"Reordered DataFrame shape {reordered_df.shape} does not match original DataFrame shape {recurse_df.shape}"
        assert recurse_df["original_index"].is_unique, "Passed in recurse index contains duplicates!"
        assert reordered_df["original_index"].is_unique, "Reordered index contains duplicates!"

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

        # Final sort to make ordering deterministic across full dataset
        final_df = final_df.sort_values(by=final_df.columns.to_list(), axis=0)
        return final_df, []

# EVOLVE-BLOCK-END