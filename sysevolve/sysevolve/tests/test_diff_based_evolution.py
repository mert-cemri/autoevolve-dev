"""
Test diff-based evolution functionality
"""

import pytest
from sysevolve.config import Config
from sysevolve.utils.code_utils import extract_diffs, apply_diff, format_diff_summary


def test_diff_extraction():
    """Test that diff blocks are correctly extracted from LLM responses"""
    diff_text = """Here are some improvements:

<<<<<<< SEARCH
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
=======
def fibonacci(n):
    if n <= 1:
        return n
    # Use memoization for better performance
    memo = {}
    def fib_memo(n):
        if n in memo:
            return memo[n]
        if n <= 1:
            return n
        memo[n] = fib_memo(n-1) + fib_memo(n-2)
        return memo[n]
    return fib_memo(n)
>>>>>>> REPLACE

This should improve performance significantly."""

    diff_blocks = extract_diffs(diff_text)
    assert len(diff_blocks) == 1
    search_text, replace_text = diff_blocks[0]
    assert "def fibonacci(n):" in search_text
    assert "memoization" in replace_text


def test_diff_application():
    """Test that diffs are correctly applied to original code"""
    original_code = """def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

def main():
    result = fibonacci(10)
    print(f"Fibonacci(10) = {result}")
    return result"""

    diff_text = """<<<<<<< SEARCH
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
=======
def fibonacci(n):
    if n <= 1:
        return n
    # Use memoization for better performance
    memo = {}
    def fib_memo(n):
        if n in memo:
            return memo[n]
        if n <= 1:
            return n
        memo[n] = fib_memo(n-1) + fib_memo(n-2)
        return memo[n]
    return fib_memo(n)
>>>>>>> REPLACE"""

    modified_code = apply_diff(original_code, diff_text)
    assert "memoization" in modified_code
    assert "memo = {}" in modified_code
    assert "def fib_memo(n):" in modified_code


def test_diff_summary():
    """Test that diff summaries are correctly formatted"""
    diff_blocks = [
        ("def fibonacci(n):\n    if n <= 1:\n        return n", 
         "def fibonacci(n):\n    if n <= 1:\n        return n\n    # Use memoization"),
        ("return fibonacci(n-1) + fibonacci(n-2)", 
         "return fib_memo(n)")
    ]
    
    summary = format_diff_summary(diff_blocks)
    assert "Change 1:" in summary
    assert "Change 2:" in summary
    assert "3 lines" in summary  # First change has 3 lines


def test_config_diff_based_evolution():
    """Test that diff_based_evolution configuration option works"""
    config = Config()
    assert config.diff_based_evolution == False  # Default should be False
    
    config.diff_based_evolution = True
    assert config.diff_based_evolution == True
    
    # Test from dict
    config_dict = {"diff_based_evolution": True}
    config_from_dict = Config.from_dict(config_dict)
    assert config_from_dict.diff_based_evolution == True


def test_no_diffs_found():
    """Test handling when no valid diffs are found"""
    text_without_diffs = "This is just regular text without any diff markers."
    diff_blocks = extract_diffs(text_without_diffs)
    assert len(diff_blocks) == 0


def test_multiple_diffs():
    """Test handling multiple diff blocks in a single response"""
    multi_diff_text = """Here are multiple improvements:

<<<<<<< SEARCH
def slow_function():
    return sum(range(1000))
=======
def fast_function():
    return 1000 * 999 // 2
>>>>>>> REPLACE

And another change:

<<<<<<< SEARCH
print("Hello")
=======
print("Hello, World!")
>>>>>>> REPLACE"""

    diff_blocks = extract_diffs(multi_diff_text)
    assert len(diff_blocks) == 2
    
    # Test applying multiple diffs
    original_code = """def slow_function():
    return sum(range(1000))

print("Hello")"""
    
    modified_code = apply_diff(original_code, multi_diff_text)
    assert "fast_function" in modified_code
    assert "Hello, World!" in modified_code
