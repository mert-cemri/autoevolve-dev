# EVOLVE-BLOCK-START

import pandas as pd
from solver import Algorithm
from typing import Tuple, List, Dict
from functools import lru_cache
from collections import Counter
import networkx as nx
import math
import heapq
from concurrent.futures import ThreadPoolExecutor


class Evolved(Algorithm):
    """
    Dependency-aware entropy heuristic ordering with stable multi-key sort
    """

    def __init__(self, df: pd.DataFrame = None):
        self.df = df
        self.dep_graph = None
        self.num_rows = 0
        self.num_cols = 0
        self.column_stats = None
        self.val_len = None
        self.row_stop = None
        self.col_stop = None
        self.base = 2000

    # --- Utility methods ---

    def _compute_column_entropy(self, s: pd.Series) -> float:
        if s.empty:
            return 0.0
        counts = s.value_counts(dropna=False)
        n = float(len(s))
        if n == 0.0:
            return 0.0
        entropy = 0.0
        for c in counts.values:
            p = c / n
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy

    def _compute_column_score(self, s: pd.Series) -> float:
        # Repetition ratio, normalized entropy, and inverse average value "length"
        n = len(s)
        if n == 0:
            return 0.0
        nunique = s.nunique(dropna=False)
        repetition_ratio = 1.0 - (float(nunique) / float(n)) if n > 0 else 0.0

        entropy = self._compute_column_entropy(s)
        max_entropy = math.log2(nunique) if nunique > 1 else 0.0
        entropy_component = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 1.0

        # Average "length" using the provided length function
        avg_len = s.map(self.calculate_length).mean() if n > 0 else 0.0
        inv_length_component = 1.0 / (1.0 + (avg_len if avg_len is not None else 0.0))

        # Weight repetition more, then entropy, then inverse length
        score = 2.0 * repetition_ratio + entropy_component + 0.25 * inv_length_component
        return float(score)

    def _score_columns(self, df: pd.DataFrame, columns: List[str], parallel: bool = True) -> Dict[str, float]:
        scores: Dict[str, float] = {}

        def compute(col: str) -> Tuple[str, float]:
            return col, self._compute_column_score(df[col])

        if parallel and len(columns) > 1:
            with ThreadPoolExecutor() as ex:
                for col, sc in ex.map(lambda c: compute(c), columns):
                    scores[col] = sc
        else:
            for c in columns:
                scores[c] = self._compute_column_score(df[c])
        return scores

    def _topological_priority_order(self, cols: List[str], deps: List[Tuple[str, str]], scores: Dict[str, float]) -> List[str]:
        # Kahn's algorithm with max-heap by score to respect dependencies while prioritizing higher scores
        graph_in = {c: 0 for c in cols}
        graph_out = {c: [] for c in cols}
        for a, b in deps:
            if a in graph_in and b in graph_in:
                graph_out[a].append(b)
                graph_in[b] += 1

        heap = []
        for c in cols:
            if graph_in[c] == 0:
                heapq.heappush(heap, (-scores.get(c, 0.0), c))

        order = []
        while heap:
            _, c = heapq.heappop(heap)
            order.append(c)
            for nei in graph_out[c]:
                graph_in[nei] -= 1
                if graph_in[nei] == 0:
                    heapq.heappush(heap, (-scores.get(nei, 0.0), nei))

        # If cycle exists, append remaining columns by score
        if len(order) < len(cols):
            remaining = [c for c in cols if c not in order]
            remaining.sort(key=lambda x: scores.get(x, 0.0), reverse=True)
            order.extend(remaining)

        return order

    def get_dependent_columns(self, col: str) -> List[str]:
        if self.dep_graph is None or not self.dep_graph.has_node(col):
            return []
        return list(nx.descendants(self.dep_graph, col))

    @lru_cache(maxsize=None)
    def get_cached_dependent_columns(self, col: str) -> List[str]:
        return self.get_dependent_columns(col)

    def fixed_reorder(self, df: pd.DataFrame, row_sort: bool = True) -> Tuple[pd.DataFrame, List[List[str]]]:
        # Use entropy/repetition based ordering as a "fixed" strategy
        if df.empty:
            return df, []

        cols = df.columns.tolist()
        # If the last column is original_index, do not include in scoring
        cols_to_score = [c for c in cols if c != "original_index"]
        scores = self._score_columns(df, cols_to_score, parallel=False)
        # No dependencies considered here; just sort by score
        ordered_cols = sorted(cols_to_score, key=lambda c: scores.get(c, 0.0), reverse=True)
        if "original_index" in cols:
            ordered_cols.append("original_index")

        reordered_df = df[ordered_cols]
        if row_sort:
            sort_cols = [c for c in ordered_cols if c != "original_index"]
            reordered_df = reordered_df.sort_values(by=sort_cols, kind="mergesort") if sort_cols else reordered_df
        return reordered_df, [ordered_cols] * len(df)

    # Legacy interface methods retained for compatibility but simplified

    def find_max_group_value(self, df: pd.DataFrame, value_counts: Dict, early_stop: int = 0) -> str:
        # Not used in new approach; fall back to most frequent value overall if needed
        if df.empty:
            return None
        vc = Counter(df.stack())
        if not vc:
            return None
        v, c = vc.most_common(1)[0]
        return v if c >= early_stop else None

    def reorder_columns_for_value(self, row, value, column_names, grouped_rows_len: int = 1):
        # Compatibility stub: return row values and columns containing value
        cols_with_value = []
        vals = []
        for idx, col in enumerate(column_names):
            attr = col
            if hasattr(row, col):
                v = getattr(row, col)
            elif hasattr(row, col.replace(" ", "_")):
                attr = col.replace(" ", "_")
                v = getattr(row, attr)
            else:
                attr = f"_{idx}"
                v = getattr(row, attr) if hasattr(row, attr) else None
            vals.append(v)
            if v == value:
                cols_with_value.append(col)
        return vals, cols_with_value

    def column_recursion(self, result_df, max_value, grouped_rows, row_stop, col_stop, early_stop):
        # Bypass recursion in new approach
        return grouped_rows.copy(), Counter(grouped_rows.stack())

    def recursive_reorder(
        self,
        df: pd.DataFrame,
        value_counts: Dict,
        early_stop: int = 0,
        original_columns: List[str] = None,
        row_stop: int = 0,
        col_stop: int = 0,
    ) -> Tuple[pd.DataFrame, List[List[str]]]:
        # Fallback to fixed reorder under new strategy
        return self.fixed_reorder(df, row_sort=True)

    def recursive_split_and_reorder(self, df: pd.DataFrame, original_columns: List[str] = None, early_stop: int = 0):
        # Fallback to fixed reorder for split as well
        return self.fixed_reorder(df, row_sort=True)[0]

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
        # Fast path and constraints: do not change row order, only columns
        if df is None or df.shape[0] == 0 or df.shape[1] == 0:
            return df, []

        cols: List[str] = list(df.columns)
        n_rows, n_cols = df.shape

        # Vectorized per-cell string length squared (PHC weight)
        str_df = df.astype(str)
        len2_df = str_df.apply(lambda s: s.str.len() ** 2)
        len2 = len2_df.to_numpy()

        # Vectorized equality with previous/next rows (NaN != NaN semantics preserved by pandas)
        eq_prev = df.eq(df.shift(1)).to_numpy()
        eq_next = df.eq(df.shift(-1)).to_numpy()

        # Global per-column expected hit weight across adjacent pairs
        if n_rows > 1:
            col_weight = (eq_prev[1:, :] * len2[1:, :]).sum(axis=0)
        else:
            col_weight = len2.sum(axis=0) * 0.0

        # Tie-breaker: average length squared
        avg_len2 = len2.mean(axis=0)

        # Base global column order maximizing expected PHC
        base_idx = list(range(n_cols))
        base_idx.sort(key=lambda j: (col_weight[j], avg_len2[j], cols[j]), reverse=True)
        base_order = [cols[j] for j in base_idx]
        base_rank = {c: i for i, c in enumerate(base_order)}
        col_to_idx = {c: i for i, c in enumerate(cols)}

        # Per-row column orderings to maximize prefix reuse
        orders: List[List[str]] = []

        if n_rows == 1:
            orders.append(base_order)
            return df[base_order], orders

        # Row 0: seed by favoring columns that will match row 1 (look-ahead)
        good0 = [c for c in cols if bool(eq_next[0, col_to_idx[c]])]
        good0.sort(key=lambda c: (len2[min(1, n_rows - 1), col_to_idx[c]], -base_rank[c], c), reverse=True)
        rest0 = [c for c in base_order if c not in good0]
        orders.append(good0 + rest0)

        # Subsequent rows: preserve longest matching prefix with previous order,
        # then favor columns likely to match the next row, finally fall back to base order.
        for r in range(1, n_rows):
            prev_order = orders[r - 1]

            # Longest matching prefix with previous row (must stay at front for prefix hit)
            prefix = []
            for c in prev_order:
                if bool(eq_prev[r, col_to_idx[c]]):
                    prefix.append(c)
                else:
                    break

            prefix_set = set(prefix)
            remaining = [c for c in base_order if c not in prefix_set]

            if r < n_rows - 1:
                good_next = [c for c in remaining if bool(eq_next[r, col_to_idx[c]])]
                # Weight look-ahead by next-row length and respect global base rank as tie-breaker
                good_next.sort(
                    key=lambda c: (len2[r + 1, col_to_idx[c]], -base_rank[c], c),
                    reverse=True,
                )
                rest = [c for c in remaining if c not in good_next]
                rest.sort(key=lambda c: base_rank[c])
                order_r = prefix + good_next + rest
            else:
                # Last row: no look-ahead
                remaining.sort(key=lambda c: base_rank[c])
                order_r = prefix + remaining

            orders.append(order_r)

        final_df = df[base_order]
        return final_df, orders

# EVOLVE-BLOCK-END