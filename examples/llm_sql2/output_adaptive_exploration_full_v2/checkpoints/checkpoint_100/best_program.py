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
        # Sequential processing is faster in CPython than spawning many threads for small rows
        col_names = grouped_rows.columns.tolist()
        for row in grouped_rows.itertuples(index=False):
            reordered_row, cols_settled = self.reorder_columns_for_value(row, max_value, col_names, len(grouped_rows))
            result_df.loc[len(result_df)] = reordered_row

        grouped_value_counts = Counter()
        if not result_df.empty:
            # Group by the first column
            grouped_result_df = result_df.groupby(result_df.columns[0], sort=False)
            # Compute counts without creating a stacked Series and ignore NaNs
            flat_vals = [v for v in grouped_rows.to_numpy().ravel() if pd.notna(v)]
            grouped_value_counts = Counter(flat_vals)

            for _, group in grouped_result_df:
                if group[group.columns[0]].iloc[0] != max_value:
                    continue

                dependent_cols = self.get_cached_dependent_columns(group.columns[0])
                length_of_settle_cols = len(cols_settled)

                if dependent_cols:
                    assert length_of_settle_cols >= 1, f"Dependent columns should be no less than 1, but got {length_of_settle_cols}"
                    group_remainder = group.iloc[:, length_of_settle_cols:]
                else:
                    group_remainder = group.iloc[:, 1:]

                # Value counts for the remainder
                rem_flat = [v for v in group_remainder.to_numpy().ravel() if pd.notna(v)]
                grouped_remainder_value_counts = Counter(rem_flat)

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
            # Use NumPy path to count values quickly and ignore NaNs to align with val_len keys
            flat_vals = [v for v in df.to_numpy().ravel() if pd.notna(v)]
            initial_value_counts = Counter(flat_vals)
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
        # Treat missing values as zero payoff to avoid overvaluing NaNs/None
        try:
            if value is None or pd.isna(value):
                return 0
        except Exception:
            pass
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
        # Prefix-aware, vectorized per-row column ordering with lookahead to maximize PHC.
        if df is None or df.shape[0] == 0 or df.shape[1] == 0:
            return df, []

        n_rows = len(df)
        cols = list(df.columns)
        n_cols = len(cols)
        col_to_idx = {c: i for i, c in enumerate(cols)}

        # NumPy array view for fast comparisons
        arr = df[cols].to_numpy(copy=False)
        len2 = self.calculate_length

        # Precompute equality masks vs previous and next rows (NaNs won't match, as desired)
        if n_rows >= 2:
            eq_prev_np = (arr[1:] == arr[:-1])
            eq_next_np = (arr[:-1] == arr[1:])
            eq_prev = [[False] * n_cols] + [list(row) for row in eq_prev_np]
            eq_next = [list(row) for row in eq_next_np] + [[False] * n_cols]
            match_counts = eq_prev_np.sum(axis=0)
            denom = float(n_rows - 1)
        else:
            eq_prev = [[False] * n_cols for _ in range(n_rows)]
            eq_next = [[False] * n_cols for _ in range(n_rows)]
            match_counts = [0] * n_cols
            denom = 1.0

        # Strong global base order favoring columns that frequently match consecutively
        sample_n = min(512, n_rows)
        avg_len2: Dict[str, float] = {}
        for j, c in enumerate(cols):
            total = 0.0
            for r in range(sample_n):
                total += len2(arr[r, j])
            avg_len2[c] = (total / sample_n) if sample_n else 0.0
        nunique = {c: df[c].nunique(dropna=False) for c in cols}
        if n_rows >= 2:
            mc = {c: int(match_counts[col_to_idx[c]]) for c in cols}
            base_order = sorted(cols, key=lambda c: (-mc[c], nunique[c], -avg_len2[c], c))
        else:
            base_order = sorted(cols, key=lambda c: (nunique[c], -avg_len2[c], c))
        base_pos = {c: i for i, c in enumerate(base_order)}

        orders: List[List[str]] = []

        # Row 0: seed to maximize reuse with row 1
        if n_rows >= 2:
            first_matches = []
            for j, c in enumerate(cols):
                if eq_next[0][j]:
                    try:
                        s = len2(arr[0, j])
                    except Exception:
                        s = 0
                    first_matches.append((c, s))
            first_matches.sort(key=lambda t: (-t[1], base_pos[t[0]]))
            first_cols = [c for c, _ in first_matches]
            seen = set(first_cols)
            order0 = first_cols + [c for c in base_order if c not in seen]
        else:
            order0 = base_order
        orders.append(order0)

        # Subsequent rows: cross-column prefix growth by mirroring previous row's value sequence,
        # then order the remainder to help next-row reuse.
        for r in range(1, n_rows):
            prev_order = orders[r - 1]
            prev_row = arr[r - 1]
            curr_row = arr[r]

            # Map value -> list of candidate column indices in current row (only hashable values)
            val_to_cols: Dict = {}
            for j in range(n_cols):
                v = curr_row[j]
                try:
                    _ = hash(v)
                except Exception:
                    continue
                lst = val_to_cols.get(v)
                if lst is None:
                    val_to_cols[v] = [j]
                else:
                    lst.append(j)

            used_idx = set()
            prefix_cols: List[str] = []

            # Grow prefix by following previous row's ordered values
            for c_prev in prev_order:
                j_prev = col_to_idx[c_prev]
                v_target = prev_row[j_prev]

                chosen_j = None
                # Prefer same column if it matches and is unused
                if j_prev not in used_idx:
                    try:
                        if curr_row[j_prev] == v_target:
                            chosen_j = j_prev
                    except Exception:
                        pass

                if chosen_j is None:
                    candidates = val_to_cols.get(v_target, [])
                    best_j = None
                    best_key = None
                    for j in candidates:
                        if j in used_idx:
                            continue
                        also_next = (r < n_rows - 1 and eq_next[r][j])
                        s = len2(curr_row[j])
                        # Sort key: prefer also matching next row, then larger length^2, then stable by base order
                        key = (not also_next, -s, base_pos[cols[j]])
                        if best_key is None or key < best_key:
                            best_key = key
                            best_j = j
                    chosen_j = best_j

                if chosen_j is None:
                    break
                used_idx.add(chosen_j)
                prefix_cols.append(cols[chosen_j])

            # Remainder: order to help next-row reuse without affecting current prefix
            remaining_cols = [c for c in base_order if col_to_idx[c] not in used_idx]
            if r < n_rows - 1:
                remaining_cols.sort(
                    key=lambda c: (
                        not eq_next[r][col_to_idx[c]],
                        -len2(curr_row[col_to_idx[c]]),
                        base_pos[c],
                    )
                )
            orders.append(prefix_cols + remaining_cols)

        df_out = df[base_order]
        return df_out, orders