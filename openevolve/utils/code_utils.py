"""
Utilities for code parsing, diffing, and manipulation
"""

import re
from typing import Dict, List, Optional, Tuple, Union


def parse_evolve_blocks(code: str) -> List[Tuple[int, int, str]]:
    """
    Parse evolve blocks from code

    Args:
        code: Source code with evolve blocks

    Returns:
        List of tuples (start_line, end_line, block_content)
    """
    lines = code.split("\n")
    blocks = []

    in_block = False
    start_line = -1
    block_content = []

    for i, line in enumerate(lines):
        if "# EVOLVE-BLOCK-START" in line:
            in_block = True
            start_line = i
            block_content = []
        elif "# EVOLVE-BLOCK-END" in line and in_block:
            in_block = False
            blocks.append((start_line, i, "\n".join(block_content)))
        elif in_block:
            block_content.append(line)

    return blocks


def apply_diff(original_code: str, diff_text: str) -> str:
    """
    Apply a diff to the original code

    Args:
        original_code: Original source code
        diff_text: Diff in the SEARCH/REPLACE format

    Returns:
        Modified code
    """
    # Split into lines for easier processing
    original_lines = original_code.split("\n")
    result_lines = original_lines.copy()

    # Extract diff blocks
    diff_blocks = extract_diffs(diff_text)

    # Apply each diff block
    for search_text, replace_text in diff_blocks:
        search_lines = search_text.split("\n")
        replace_lines = replace_text.split("\n")

        # Find where the search pattern starts in the original code
        for i in range(len(result_lines) - len(search_lines) + 1):
            if result_lines[i : i + len(search_lines)] == search_lines:
                # Replace the matched section
                result_lines[i : i + len(search_lines)] = replace_lines
                break

    return "\n".join(result_lines)


def extract_diffs(diff_text: str) -> List[Tuple[str, str]]:
    """
    Extract diff blocks from the diff text

    Args:
        diff_text: Diff in the SEARCH/REPLACE format

    Returns:
        List of tuples (search_text, replace_text)
    """
    diff_pattern = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"
    diff_blocks = re.findall(diff_pattern, diff_text, re.DOTALL)
    return [(match[0].rstrip(), match[1].rstrip()) for match in diff_blocks]


def parse_full_rewrite(llm_response: str, language: str = "python") -> Optional[str]:
    """
    Extract a full rewrite from an LLM response by trimming to fenced code blocks.

    Prefers language-specific fenced blocks (e.g., ```python), otherwise falls back
    to any fenced block. If multiple blocks are present, returns the longest.

    Args:
        llm_response: Response from the LLM
        language: Programming language label to prioritize (e.g., "python")

    Returns:
        Extracted code (inside fences) or None if no fenced code found
    """
    if not llm_response:
        return None

    # Normalize common aliases for language labels
    lang_labels = [language.lower()]
    if language.lower() in {"python", "py"}:
        lang_labels = ["python", "py"]

    # Helper: trim non-code preface and trailing prose inside the block
    def _trim_code_heuristic(block: str, *, strict: bool = False) -> Optional[str]:
        if not block:
            return None if strict else block
        lines = block.split("\n")

        # Code-like line patterns (Python-oriented but reasonably general)
        code_like_patterns = [
            r"^#!/usr/bin/env\s+\w+",
            r"^\s*from\s+\w[\w\.]*\s+import\s+",
            r"^\s*import\s+\w",
            r"^\s*def\s+\w+\s*\(",
            r"^\s*class\s+\w+\s*\(",
            r"^\s*@\w+",  # decorators
            r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:",
            r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*",  # simple assignments
            r"^\s*return\b",
            r"^\s*print\(",
        ]
        code_like_regex = re.compile("(" + ")|(".join(code_like_patterns) + ")")

        # Find first code-like line
        found_start = False
        start_idx = 0
        for i, line in enumerate(lines):
            if code_like_regex.search(line):
                start_idx = i
                found_start = True
                break

        # If no start found, optionally be strict
        if not found_start:
            return None if strict else block.strip()

        # Find last code-like line (scan from end)
        end_idx = len(lines) - 1
        for j in range(len(lines) - 1, -1, -1):
            if lines[j].strip() == "":
                continue
            # Do NOT treat generic headings (ending with ':') as code-like
            if code_like_regex.search(lines[j]):
                end_idx = j
                break

        # Further trim trailing explanation sections if present
        # Cut at a dashed separator or an 'Explanation of improvements' heading
        cut_idx = None
        separator_regex = re.compile(r"^\s*-{10,}\s*$")
        explanation_regex = re.compile(r"^\s*Explanation of improvements\s*:?", re.IGNORECASE)
        for i in range(start_idx, end_idx + 1):
            if separator_regex.match(lines[i]) or explanation_regex.match(lines[i]):
                cut_idx = i - 1
                break

        effective_end = end_idx if cut_idx is None else max(start_idx, cut_idx)

        trimmed = "\n".join(lines[start_idx : effective_end + 1]).strip()
        if not trimmed:
            return None if strict else block.strip()
        return trimmed

    # 1) Try language-specific fenced blocks (case-insensitive label match)
    lang_block_regexes = [
        rf"```\s*{re.escape(label)}\s*\n([\s\S]*?)```" for label in lang_labels
    ]
    lang_blocks: list[str] = []
    for pattern in lang_block_regexes:
        lang_blocks.extend(re.findall(pattern, llm_response, re.IGNORECASE))

    if lang_blocks:
        # Choose the longest code block
        best = max(lang_blocks, key=lambda s: len(s or ""))
        return _trim_code_heuristic(best.strip())

    # 2) Fallback to any fenced code block (no language label)
    any_blocks = re.findall(r"```\s*\n([\s\S]*?)```", llm_response)
    if any_blocks:
        best = max(any_blocks, key=lambda s: len(s or ""))
        return _trim_code_heuristic(best.strip())

    # 3) No fenced code found -> attempt heuristic trim on entire response
    trimmed = _trim_code_heuristic(llm_response, strict=True)
    if trimmed:
        return trimmed

    # Still nothing code-like detected; return None to avoid evaluating prose
    return None


def format_diff_summary(diff_blocks: List[Tuple[str, str]]) -> str:
    """
    Create a human-readable summary of the diff

    Args:
        diff_blocks: List of (search_text, replace_text) tuples

    Returns:
        Summary string
    """
    summary = []

    for i, (search_text, replace_text) in enumerate(diff_blocks):
        search_lines = search_text.strip().split("\n")
        replace_lines = replace_text.strip().split("\n")

        # Create a short summary
        if len(search_lines) == 1 and len(replace_lines) == 1:
            summary.append(f"Change {i+1}: '{search_lines[0]}' to '{replace_lines[0]}'")
        else:
            search_summary = (
                f"{len(search_lines)} lines" if len(search_lines) > 1 else search_lines[0]
            )
            replace_summary = (
                f"{len(replace_lines)} lines" if len(replace_lines) > 1 else replace_lines[0]
            )
            summary.append(f"Change {i+1}: Replace {search_summary} with {replace_summary}")

    return "\n".join(summary)


def calculate_edit_distance(code1: str, code2: str) -> int:
    """
    Calculate the Levenshtein edit distance between two code snippets

    Args:
        code1: First code snippet
        code2: Second code snippet

    Returns:
        Edit distance (number of operations needed to transform code1 into code2)
    """
    if code1 == code2:
        return 0

    # Simple implementation of Levenshtein distance
    m, n = len(code1), len(code2)
    dp = [[0 for _ in range(n + 1)] for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if code1[i - 1] == code2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # deletion
                dp[i][j - 1] + 1,  # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )

    return dp[m][n]


def extract_code_language(code: str) -> str:
    """
    Try to determine the language of a code snippet

    Args:
        code: Code snippet

    Returns:
        Detected language or "unknown"
    """
    # Look for common language signatures
    if re.search(r"^(import|from|def|class)\s", code, re.MULTILINE):
        return "python"
    elif re.search(r"^(package|import java|public class)", code, re.MULTILINE):
        return "java"
    elif re.search(r"^(#include|int main|void main)", code, re.MULTILINE):
        return "cpp"
    elif re.search(r"^(function|var|let|const|console\.log)", code, re.MULTILINE):
        return "javascript"
    elif re.search(r"^(module|fn|let mut|impl)", code, re.MULTILINE):
        return "rust"
    elif re.search(r"^(SELECT|CREATE TABLE|INSERT INTO)", code, re.MULTILINE):
        return "sql"

    return "unknown"


def count_line_changes(diff_blocks: List[Tuple[str, str]]) -> int:
    """
    Count total line changes across all diff blocks

    Args:
        diff_blocks: List of (search_text, replace_text) tuples

    Returns:
        Total number of line changes
    """
    total = 0
    for search, replace in diff_blocks:
        search_lines = len(search.split("\n"))
        replace_lines = len(replace.split("\n"))
        total += max(search_lines, replace_lines)
    return total
