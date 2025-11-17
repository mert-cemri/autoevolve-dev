"""
Code analysis utilities for multi-child generation

Provides hybrid static + LLM approach summarization to understand
what optimization strategies different code variants use.
"""

import ast
import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# Optimization functions to detect in code
OPTIMIZATION_FUNCTIONS = {
    'jit', 'vmap', 'pmap', 'grad', 'value_and_grad',  # JAX
    'njit', 'vectorize', 'stencil', 'cuda', 'guvectorize',  # Numba
    'minimize', 'optimize', 'fsolve', 'root', 'least_squares',  # scipy.optimize
    'einsum', 'tensordot', 'matmul', 'dot',  # Array operations
    'compile', 'jit_compile', 'script',  # PyTorch
}


@dataclass
class CodeFingerprint:
    """Objective facts about code structure extracted via static analysis"""

    imports: Set[str]  # All imported modules
    function_calls: Set[str]  # Optimization-related function calls
    control_structures: Dict[str, int]  # {loops: 3, recursion: 0, comprehensions: 5}
    code_length: int  # Lines of code

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict"""
        return {
            "imports": sorted(self.imports),
            "function_calls": sorted(self.function_calls),
            "control_structures": self.control_structures,
            "code_length": self.code_length,
        }


@dataclass
class ApproachSummary:
    """Complete approach summary combining static + semantic analysis"""

    # Static facts
    fingerprint: CodeFingerprint

    # LLM-generated semantic understanding
    strategy_description: str  # "Hexagonal grid construction with scipy optimization refinement"
    optimization_dimensions: List[str]  # ["Geometric construction", "Numerical refinement"]
    novelty_aspects: List[str]  # ["Uses variable radii", "Hybrid construction + optimization"]

    def __str__(self) -> str:
        return f"{self.strategy_description}\nKey aspects: {', '.join(self.novelty_aspects)}"


def extract_code_fingerprint(code: str) -> CodeFingerprint:
    """Extract objective code characteristics via AST analysis"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        logger.warning(f"Failed to parse code for fingerprinting: {e}")
        # Return empty fingerprint on parse error
        return CodeFingerprint(
            imports=set(),
            function_calls=set(),
            control_structures={},
            code_length=len(code.split('\n')),
        )

    # Extract imports
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)

    # Extract optimization-related function calls
    optimization_calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in OPTIMIZATION_FUNCTIONS:
                    optimization_calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in OPTIMIZATION_FUNCTIONS:
                    optimization_calls.add(node.func.attr)

    # Count control structures
    control_structures = {
        'for_loops': sum(1 for node in ast.walk(tree) if isinstance(node, ast.For)),
        'while_loops': sum(1 for node in ast.walk(tree) if isinstance(node, ast.While)),
        'list_comprehensions': sum(1 for node in ast.walk(tree) if isinstance(node, ast.ListComp)),
        'recursion': count_recursive_calls(tree),
    }

    return CodeFingerprint(
        imports=imports,
        function_calls=optimization_calls,
        control_structures=control_structures,
        code_length=len(code.split('\n')),
    )


def count_recursive_calls(tree: ast.AST) -> int:
    """Detect recursive function calls"""
    recursive_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_name = node.name
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    if isinstance(child.func, ast.Name) and child.func.id == func_name:
                        recursive_count += 1
    return recursive_count


async def summarize_approach(code: str, llm_ensemble, config) -> ApproachSummary:
    """
    Hybrid approach: static fingerprinting + LLM semantic analysis

    Args:
        code: Source code to analyze
        llm_ensemble: LLM ensemble for semantic analysis
        config: Config object with multi_child settings

    Returns:
        ApproachSummary with fingerprint + semantic understanding
    """
    # Step 1: Extract objective fingerprint (fast, deterministic)
    fingerprint = extract_code_fingerprint(code)

    # Step 2: LLM semantic analysis (accurate, flexible)
    code_preview_chars = getattr(config.multi_child, 'code_preview_chars', 10000)
    code_preview = code[:code_preview_chars] if len(code) > code_preview_chars else code
    truncated = len(code) > code_preview_chars

    semantic_prompt = f"""Analyze this code and provide a concise summary of its optimization approach.

CODE:
```python
{code_preview}
{'...(truncated)' if truncated else ''}
```

STATIC ANALYSIS:
- Imports: {', '.join(sorted(fingerprint.imports)) if fingerprint.imports else 'None'}
- Optimization functions used: {', '.join(sorted(fingerprint.function_calls)) if fingerprint.function_calls else 'None'}
- Control structures: {fingerprint.control_structures}

Provide a structured summary:
1. STRATEGY (1-2 sentences): What is the core optimization approach?
2. DIMENSIONS (2-3 items): What optimization dimensions does this explore? (e.g., "Geometric construction", "GPU acceleration", "Numerical optimization")
3. NOVELTY (2-3 items): What makes this approach distinct or novel? (e.g., "Uses variable radii", "Hybrid JAX + scipy approach")

Format as JSON:
{{
    "strategy_description": "...",
    "optimization_dimensions": ["...", "..."],
    "novelty_aspects": ["...", "..."]
}}
"""

    # Use secondary (cheaper) model for summarization if available
    # Otherwise fall back to primary ensemble
    summarization_max_tokens = getattr(config.multi_child, 'summarization_max_tokens', 300)

    try:
        # Try to use a cheaper model for summarization
        # Check if ensemble has a secondary model
        if hasattr(llm_ensemble, 'models') and len(llm_ensemble.models) > 1:
            # Use the last model (typically secondary/cheaper)
            response = await llm_ensemble.models[-1].generate(
                messages=[{"role": "user", "content": semantic_prompt}],
                temperature=0.3,
                max_tokens=summarization_max_tokens,
            )
        else:
            # Fall back to regular generation
            response = await llm_ensemble.generate_with_context(
                system_message="You are a code analysis expert. Provide concise, structured analysis.",
                messages=[{"role": "user", "content": semantic_prompt}],
                temperature=0.3,
                max_tokens=summarization_max_tokens,
            )
    except Exception as e:
        logger.warning(f"LLM summarization failed: {e}. Using static fallback.")
        raise  # Let summarize_approach_safe handle the fallback

    # Parse JSON response
    try:
        # Try to extract JSON from response (might have markdown formatting)
        response_text = response.strip()
        if '```json' in response_text:
            # Extract JSON from markdown code block
            start = response_text.find('```json') + 7
            end = response_text.find('```', start)
            response_text = response_text[start:end].strip()
        elif '```' in response_text:
            # Extract from generic code block
            start = response_text.find('```') + 3
            end = response_text.find('```', start)
            response_text = response_text[start:end].strip()

        semantic_data = json.loads(response_text)
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse JSON from LLM response: {e}. Response: {response[:200]}")
        raise  # Let summarize_approach_safe handle the fallback

    return ApproachSummary(
        fingerprint=fingerprint,
        strategy_description=semantic_data.get("strategy_description", "Unknown strategy"),
        optimization_dimensions=semantic_data.get("optimization_dimensions", []),
        novelty_aspects=semantic_data.get("novelty_aspects", []),
    )


async def summarize_approach_safe(code: str, llm_ensemble, config) -> ApproachSummary:
    """
    Wrapper with fallback to static-only analysis if LLM fails

    Args:
        code: Source code to analyze
        llm_ensemble: LLM ensemble for semantic analysis
        config: Config object

    Returns:
        ApproachSummary (uses static-only fallback if LLM fails)
    """
    try:
        return await summarize_approach(code, llm_ensemble, config)
    except Exception as e:
        logger.warning(f"LLM summarization failed: {e}. Using static fallback.")
        fingerprint = extract_code_fingerprint(code)

        # Generate simple summary from fingerprint
        if fingerprint.imports:
            strategy = f"Code using {', '.join(list(fingerprint.imports)[:3])}"
        else:
            strategy = "Pure Python implementation"

        dimensions = [f"Uses {lib}" for lib in list(fingerprint.imports)[:3]]
        if not dimensions:
            dimensions = ["Pure algorithmic approach"]

        novelty = [
            f"Contains {count} {struct}"
            for struct, count in fingerprint.control_structures.items()
            if count > 0
        ][:3]
        if not novelty:
            novelty = ["Standard implementation"]

        return ApproachSummary(
            fingerprint=fingerprint,
            strategy_description=strategy,
            optimization_dimensions=dimensions,
            novelty_aspects=novelty,
        )


def calculate_diversity_score(summary1: ApproachSummary, summary2: ApproachSummary) -> float:
    """
    Calculate diversity between two approaches (0.0 = identical, 1.0 = completely different)

    Uses weighted combination:
    - 20% import diversity
    - 30% function call diversity
    - 50% semantic dimension diversity (most important)

    Args:
        summary1: First approach summary
        summary2: Second approach summary

    Returns:
        Diversity score in [0.0, 1.0]
    """
    # Component 1: Import diversity (0-1)
    imports1 = summary1.fingerprint.imports
    imports2 = summary2.fingerprint.imports

    if len(imports1.union(imports2)) == 0:
        import_diversity = 0.0
    else:
        import_diversity = len(imports1.symmetric_difference(imports2)) / len(imports1.union(imports2))

    # Component 2: Function call diversity (0-1)
    calls1 = summary1.fingerprint.function_calls
    calls2 = summary2.fingerprint.function_calls

    if len(calls1.union(calls2)) == 0:
        call_diversity = 0.0
    else:
        call_diversity = len(calls1.symmetric_difference(calls2)) / len(calls1.union(calls2))

    # Component 3: Optimization dimension diversity (0-1)
    dims1 = set(summary1.optimization_dimensions)
    dims2 = set(summary2.optimization_dimensions)

    if len(dims1.union(dims2)) == 0:
        dimension_diversity = 0.0
    else:
        dimension_diversity = len(dims1.symmetric_difference(dims2)) / len(dims1.union(dims2))

    # Weighted combination (semantic dimensions weighted higher)
    diversity = (
        0.2 * import_diversity +
        0.3 * call_diversity +
        0.5 * dimension_diversity  # Semantic understanding is most important
    )

    return diversity


def are_approaches_diverse(s1: ApproachSummary, s2: ApproachSummary, threshold: float = 0.3) -> bool:
    """Check if two approaches are sufficiently diverse"""
    return calculate_diversity_score(s1, s2) >= threshold
