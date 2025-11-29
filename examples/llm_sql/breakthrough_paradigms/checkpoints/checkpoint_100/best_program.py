import pandas as pd
from solver import Algorithm
from typing import Tuple, List
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from collections import Counter
try:
    import networkx as nx
except Exception:  # lazy/optional import to avoid heavy dependency cost
    nx = None
import numpy as np


class Evolved(Algorithm):
    """
    GGR algorithm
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
        # NOTE: recalculate value counts and length for each value
        value_counts = Counter(df.stack())
        weighted_counts = {val: self.val_len[val] * (count - 1) for val, count in value_counts.items()}  # if count > 1} TODO: why?
        if not weighted_counts:
            return None
        max_group_val, max_weighted_count = max(weighted_counts.items(), key=lambda x: x[1])
        if max_weighted_count < early_stop:
            return None
        return max_group_val

    def reorder_columns_for_value(self, row, value, column_names, grouped_rows_len: int = 1):
        # cols_with_value will now use attribute access instead of indexing with row[]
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
            # NOTE: experimental
            reordered_cols = []
            for col in cols_with_value:
                dependent_cols = self.get_dependent_columns(col)

                # check if dependent columns are in row, and if column exists in row attributes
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
            # NOTE: paper logic
            cols_without_value = []
            for idx, col in enumerate(column_names):
                if hasattr(row, col) and getattr(row, col) != value:
                    cols_without_value.append(col)
                elif hasattr(row, col.replace(" ", "_")) and getattr(row, col.replace(" ", "_")) != value:
                    cols_without_value.append(col)
                else:
                    # Handle some edge cases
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
        num_rows, column_stats = self.calculate_col_stats(df, enable_index=True)
        reordered_columns = [col for col, _, _, _ in column_stats]
        reordered_df = df[reordered_columns]

        assert reordered_df.shape == df.shape
        column_orderings = [reordered_columns] * num_rows

        if row_sort:
            reordered_df = reordered_df.sort_values(by=reordered_columns, axis=0)

        return reordered_df, column_orderings

    def column_recursion(self, result_df, max_value, grouped_rows, row_stop, col_stop, early_stop):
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
            # Group by the first column
            grouped_result_df = result_df.groupby(result_df.columns[0])
            grouped_value_counts = Counter(grouped_rows.stack())  # this is still faster than updating from cached value counts

            for _, group in grouped_result_df:
                if group[group.columns[0]].iloc[0] != max_value:
                    continue

                dependent_cols = self.get_cached_dependent_columns(group.columns[0])
                length_of_settle_cols = len(cols_settled)

                if dependent_cols:
                    assert length_of_settle_cols >= 1, f"Dependent columns should be no less than 1, but got {length_of_settle_cols}"

                    # test the first length_of_settle_cols columns, each column has nunique == 1
                    for col in group.columns[:length_of_settle_cols]:
                        assert group[col].nunique() == 1, f"Column {col} should have nunique == 1, but got {group[col].nunique()}"

                    # drop all the settled columns and reorder the rest
                    group_remainder = group.iloc[:, length_of_settle_cols:]
                else:
                    group_remainder = group.iloc[:, 1:]

                grouped_remainder_value_counts = Counter(group_remainder.stack())

                reordered_group_remainder, _ = self.recursive_reorder(
                    group_remainder, grouped_remainder_value_counts, early_stop=early_stop, row_stop=row_stop, col_stop=col_stop + 1
                )
                # Update the group with the reordered columns
                if dependent_cols:
                    group.iloc[:, length_of_settle_cols:] = reordered_group_remainder.values
                else:
                    group.iloc[:, 1:] = reordered_group_remainder.values

                result_df.update(group)
                break

        return result_df, grouped_value_counts

    def recursive_reorder(
        self,
        df: pd.DataFrame,
        value_counts: Dict,
        early_stop: int = 0,
        original_columns: List[str] = None,
        row_stop: int = 0,
        col_stop: int = 0,
    ) -> Tuple[pd.DataFrame, List[List[str]]]:
        if df.empty or len(df.columns) == 0 or len(df) == 0:
            return df, []

        if self.row_stop is not None and row_stop >= self.row_stop:
            return self.fixed_reorder(df)

        if self.col_stop is not None and col_stop >= self.col_stop:
            return self.fixed_reorder(df)

        if original_columns is None:
            original_columns = df.columns.tolist()

        # Find the max group value using updated counts
        max_value = self.find_max_group_value(df, value_counts, early_stop=early_stop)
        if max_value is None:
            # If there is no max value, then fall back to fixed reorder
            return self.fixed_reorder(df)

        grouped_rows = df[df.isin([max_value]).any(axis=1)]
        remaining_rows = df[~df.isin([max_value]).any(axis=1)]

        # If there is no grouped rows, return the original DataFrame
        if grouped_rows.empty:
            return self.fixed_reorder(df)

        result_df = pd.DataFrame(columns=df.columns)

        reordered_remaining_rows = pd.DataFrame(columns=df.columns)  # Initialize empty dataframe first

        # Column Recursion
        result_df, grouped_value_counts = self.column_recursion(result_df, max_value, grouped_rows, row_stop, col_stop, early_stop)

        remaining_value_counts = value_counts - grouped_value_counts  # Approach 1 - update remaining value counts with subtraction

        # Row Recursion
        reordered_remaining_rows, _ = self.recursive_reorder(
            remaining_rows, remaining_value_counts, early_stop=early_stop, row_stop=row_stop + 1, col_stop=col_stop
        )
        old_column_names = result_df.columns.tolist()
        result_cols_reset = result_df.reset_index(drop=True)
        result_rows_reset = reordered_remaining_rows.reset_index(drop=True)
        final_result_df = pd.DataFrame(result_cols_reset.values.tolist() + result_rows_reset.values.tolist())

        if row_stop == 0 and col_stop == 0:
            final_result_df.columns = old_column_names
            final_result_df.columns = final_result_df.columns.tolist()[:-1] + ["original_index"]

        return final_result_df, []

    def recursive_split_and_reorder(self, df: pd.DataFrame, original_columns: List[str] = None, early_stop: int = 0):
        """
        Recursively split the DataFrame into halves until the size is <= 1000, then apply the recursive reorder function.
        """
        if len(df) <= self.base:
            initial_value_counts = Counter(df.stack())
            return self.recursive_reorder(df, initial_value_counts, early_stop, original_columns, row_stop=0, col_stop=0)[0]

        mid_index = len(df) // 2
        df_top_half = df.iloc[:mid_index]
        df_bottom_half = df.iloc[mid_index:]

        with ThreadPoolExecutor() as executor:
            future_top = executor.submit(self.recursive_split_and_reorder, df_top_half, original_columns, early_stop)
            future_bottom = executor.submit(self.recursive_split_and_reorder, df_bottom_half, original_columns, early_stop)

        reordered_top_half = future_top.result()
        reordered_bottom_half = future_bottom.result()

        assert reordered_bottom_half.shape == df_bottom_half.shape
        reordered_df = pd.concat([reordered_top_half, reordered_bottom_half], axis=0, ignore_index=True)

        assert reordered_df.shape == df.shape

        return reordered_df

    @lru_cache(maxsize=None)
    def calculate_length(self, value):
        # Treat missing as zero contribution
        try:
            if value is None or pd.isna(value):
                return 0
        except Exception:
            pass
        if isinstance(value, bool):
            return 4 ** 2
        if isinstance(value, (int, float)) and not isinstance(value, bool):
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
        # Prefix-aligned, lookahead-aware greedy ordering (fast, cache-friendly)
        if df is None or df.shape[1] == 0 or df.shape[0] == 0:
            return df, []

        cols = list(df.columns)
        n_rows, n_cols = df.shape
        values = df.to_numpy(object)

        # Precompute length^2 per cell (as numpy array for fast reductions)
        calc = self.calculate_length
        if n_rows and n_cols:
            L = np.empty((n_rows, n_cols), dtype=np.int64)
            for r in range(n_rows):
                row_vals = values[r]
                for c in range(n_cols):
                    L[r, c] = calc(row_vals[c])
        else:
            L = np.zeros((n_rows, n_cols), dtype=np.int64)

        # Adjacent row match mask (treat null/NaN/None as not equal); vectorized for speed
        if n_rows >= 2:
            v1 = values[1:]
            v0 = values[:-1]
            comp = (v1 == v0)
            na_mask = pd.isna(v1) | pd.isna(v0)
            comp = comp & (~na_mask)
            M = np.zeros((n_rows, n_cols), dtype=bool)
            M[1:] = comp
        else:
            M = np.zeros((n_rows, n_cols), dtype=bool)

        # Column importance heuristic: freq(mode) * average string length^2
        if n_rows:
            avg_len_sq_arr = L.sum(axis=0) / max(1, n_rows)
        else:
            avg_len_sq_arr = np.zeros(n_cols, dtype=float)

        # Compute most-common-value frequency per column (ignore NaN) efficiently with pandas
        if n_cols:
            try:
                freq_max_series = df.apply(lambda s: s.value_counts(dropna=True).iloc[0] if s.size else 0, axis=0)
                freq_max_arr = freq_max_series.to_numpy(dtype=float)
            except Exception:
                # Fallback: robust per-column computation
                freq_max_list = []
                for c in range(n_cols):
                    s = pd.Series(values[:, c])
                    vc = s.value_counts(dropna=True)
                    freq_max_list.append(float(vc.iloc[0] if not vc.empty else 0.0))
                freq_max_arr = np.asarray(freq_max_list, dtype=float)
        else:
            freq_max_arr = np.zeros(n_cols, dtype=float)

        importance_arr = freq_max_arr * avg_len_sq_arr

        if n_rows >= 2:
            # Add a small stabilization from actual adjacent-row match length
            match_len_sum = (L[1:] * comp).sum(axis=0).astype(float)
            g_arr = importance_arr + 0.25 * match_len_sum
            g = g_arr.tolist()
        else:
            g = importance_arr.tolist()

        # Per-row column orderings (indices and names)
        orderings_idx: List[List[int]] = []
        column_orderings: List[List[str]] = []
        base_indices = list(range(n_cols))

        # Monte Carlo global permutation search to maximize PHC across all rows
        # Evaluate total prefix hit count for a permutation P
        def _eval_perm(perm_idx: List[int]) -> int:
            if n_rows <= 1 or n_cols == 0:
                return 0
            total = 0
            # Loop over rows; compute contiguous prefix of matches under perm
            for r in range(1, n_rows):
                for cidx in perm_idx:
                    if M[r, cidx]:
                        total += int(L[r, cidx])
                    else:
                        break
            return int(total)

        best_perm = None
        best_score = -1
        best_tiebreak = -1.0

        if n_cols > 0:
            # Candidate seeds from heuristics
            # 1) g-descending
            g_sorted = sorted(base_indices, key=lambda c: (-g[c], c))
            # 2) favor immediate next-row matches first, then g
            if n_rows >= 2:
                matched01 = [c for c in base_indices if M[1, c]]
                matched01.sort(key=lambda c: (-L[1, c], -g[c], c))
                unmatched01 = [c for c in base_indices if not M[1, c]]
                unmatched01.sort(key=lambda c: (-g[c], c))
                next_row_first = matched01 + unmatched01
            else:
                next_row_first = g_sorted[:]

            # 3) favor columns with largest total matched lengths across all boundaries
            if n_rows >= 2:
                total_match_len = (L[1:] * M[1:]).sum(axis=0).tolist()
                heavy_match = sorted(base_indices, key=lambda c: (-total_match_len[c], -g[c], c))
            else:
                heavy_match = g_sorted[:]

            candidates = []
            candidates.append(tuple(g_sorted))
            candidates.append(tuple(next_row_first))
            candidates.append(tuple(heavy_match))

            # Enumerate or sample permutations
            try:
                import math
                from itertools import permutations
            except Exception:
                permutations = None

            if n_cols <= 7 and permutations is not None:
                for perm in permutations(base_indices):
                    candidates.append(tuple(perm))
            else:
                # Monte Carlo sampling with fixed seed for reproducibility
                rng = np.random.default_rng(42)
                # Cap number of samples to keep runtime in check; scale down with large row counts
                base_samples = 300
                if n_rows > 0:
                    base_samples = int(min(300, max(60, 120000 // max(1, n_rows))))
                seen = set(candidates)
                # Always include a couple of slight perturbations around heuristic seeds
                def jitter(seed_perm, k_swaps=2, tries=10):
                    sp = list(seed_perm)
                    for _ in range(tries):
                        p = sp[:]
                        for _ in range(k_swaps):
                            i = int(rng.integers(0, n_cols))
                            j = int(rng.integers(0, n_cols))
                            p[i], p[j] = p[j], p[i]
                        tup = tuple(p)
                        if tup not in seen:
                            seen.add(tup)
                            yield tup
                for tup in list(candidates):
                    for jt in jitter(tup, k_swaps=2, tries=8):
                        candidates.append(jt)
                        if len(candidates) >= base_samples:
                            break
                    if len(candidates) >= base_samples:
                        break
                # Random permutations until budget
                while len(candidates) < base_samples:
                    p = tuple(rng.permutation(n_cols).tolist())
                    if p not in seen:
                        seen.add(p)
                        candidates.append(p)

            # Evaluate candidates, keep best by PHC, tie-break by sum of g
            for perm in candidates:
                score = _eval_perm(list(perm))
                if score > best_score:
                    best_score = score
                    best_perm = list(perm)
                    best_tiebreak = float(sum(g[c] for c in perm)) if n_cols else 0.0
                elif score == best_score:
                    tb = float(sum(g[c] for c in perm)) if n_cols else 0.0
                    if tb > best_tiebreak:
                        best_perm = list(perm)
                        best_tiebreak = tb

        # Row 0 ordering: use the globally best permutation; fallback to heuristic if needed
        if best_perm is not None:
            idx0 = best_perm
        else:
            # Fallback if no columns or no candidates
            if n_rows >= 2:
                matched01 = [c for c in base_indices if M[1][c]]
                matched01.sort(key=lambda c: (-L[1][c], -g[c], c))
                unmatched01 = [c for c in base_indices if not M[1][c]]
                unmatched01.sort(key=lambda c: (-g[c], c))
                idx0 = matched01 + unmatched01
            else:
                idx0 = sorted(base_indices, key=lambda c: (-g[c], c))

        orderings_idx.append(idx0)
        column_orderings.append([cols[i] for i in idx0])

        # Remaining rows: preserve maximal contiguous matching prefix with previous row order,
        # then order the suffix with a one-step lookahead to the next row.
        for r in range(1, n_rows):
            prev_idx = orderings_idx[r - 1]

            # Find maximal contiguous prefix that matches previous row under prev_idx
            k = 0
            while k < n_cols and M[r][prev_idx[k]]:
                k += 1

            suffix = prev_idx[k:]

            # Lookahead (1-2 steps) to maximize upcoming prefix while keeping this row's prefix intact
            if r < n_rows - 1 and suffix:
                next_match = [c for c in suffix if M[r + 1, c]]
                if r < n_rows - 2:
                    # two-step lookahead: prefer columns that also continue matching on the next boundary
                    def score(cidx):
                        s1 = L[r + 1][cidx]
                        s2 = L[r + 2][cidx] if M[r + 2, cidx] else 0
                        return (s1 + 0.5 * s2, g[cidx])
                    next_match.sort(key=lambda cidx: (-score(cidx)[0], -score(cidx)[1], cidx))
                else:
                    next_match.sort(key=lambda cidx: (-L[r + 1][cidx], -g[cidx], cidx))
                next_match_set = set(next_match)
                rest = [c for c in suffix if c not in next_match_set]
                rest.sort(key=lambda cidx: (-g[cidx], cidx))
                tail = next_match + rest
            else:
                tail = sorted(suffix, key=lambda cidx: (-g[cidx], cidx))

            order_idx = prev_idx[:k] + tail
            orderings_idx.append(order_idx)
            column_orderings.append([cols[i] for i in order_idx])

        # Return a globally reordered DataFrame for compatibility; keep rows unchanged.
        # Use row 0's ordering as a stable global column order.
        reordered_df = df[column_orderings[0]]

        return reordered_df, column_orderings