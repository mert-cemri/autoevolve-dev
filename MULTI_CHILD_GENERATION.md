# Multi-Child Generation with Orthogonal Diversity

**Status:** Design Phase
**Date:** 2025-11-16
**Inspiration:** Gram-Schmidt orthogonalization applied to code generation

---

## Core Concept

Instead of generating **1 child per iteration**, generate **C children** from each parent, where each child explores a **fundamentally different optimization approach**. Children are generated sequentially, with later children explicitly constrained to be orthogonal to earlier ones.

### Mathematical Analogy

**Gram-Schmidt Orthogonalization:**
```
v1 = u1
v2 = u2 - proj(u2 onto v1)           → orthogonal to v1
v3 = u3 - proj(u3 onto v1) - proj(u3 onto v2)  → orthogonal to v1, v2
```

**Code Generation:**
```
Child1 = generate(parent)
Child2 = generate(parent, constraint="orthogonal to Child1")
Child3 = generate(parent, constraint="orthogonal to Child1 AND Child2")
```

---

## Why This Is Powerful

1. **Diverse Exploration per Iteration**
   - 1 parent → C orthogonal approaches
   - Better sample efficiency than sequential single-child generations

2. **Escape Local Optima**
   - If Child1 gets stuck (e.g., JAX JIT), Child2 tries different axis (vectorization)
   - Parallel search in approach-space

3. **Quality-Diversity Trade-off**
   - Can keep multiple good children with different characteristics
   - Natural fit with MAP-Elites (different feature coordinates)

4. **Synergy with Exploration Mode**
   - Exploitation: 1 focused child (refine best)
   - Exploration: C diverse children (explore broadly)

---

## Design Choice: Hybrid Approach Summarization

**Key Challenge**: How do we determine if two code snippets use "orthogonal" optimization strategies?

**Rejected Alternatives**:

1. **Pure Static Analysis** (AST + import inspection)
   - ❌ Too simplistic: `import jax` doesn't tell us *how* JAX is used
   - ❌ Misses semantic meaning: Can't distinguish "JAX for GPU" vs "JAX for autodiff"
   - ❌ Hard-coded categories: What if a novel approach emerges?
   - ❌ Fails on hybrid strategies: Can't capture "uses JAX *and* scipy.optimize together"

2. **Pure LLM Analysis** (full semantic understanding)
   - ❌ Expensive: Every comparison needs LLM call
   - ❌ Slow: Adds significant latency
   - ❌ Non-deterministic: Same code might get different summaries

3. **Code Embeddings** (similarity via vector distance)
   - ❌ Captures structural similarity, not *strategic* diversity
   - ❌ Syntactically different code might have same approach (false diversity)
   - ❌ Requires embedding model and similarity thresholds

**Chosen Solution: Hybrid Static + LLM**

Combines best of both worlds:

| Component | Method | Purpose | Cost |
|-----------|--------|---------|------|
| **Fingerprinting** | Static AST analysis | Extract objective facts (imports, calls, structure) | Free, instant |
| **Semantic Summary** | LLM with structured output | Understand *what* the code does and *why* | ~$0.003/child |
| **Diversity Metric** | Weighted combination | Compare fingerprints + semantic dimensions | Free |

**Why This Works**:
- Static facts guide LLM (provides context, reduces hallucination)
- LLM provides semantic understanding static analysis can't capture
- Fallback to static-only if LLM fails (reliability)
- One LLM call per child (not per comparison) keeps cost manageable
- Structured JSON output ensures consistency

**Cost-Benefit Analysis**:
- Additional cost: ~$0.01 per exploration iteration (3 children × $0.003)
- Benefit: True semantic understanding of approach diversity
- Alternative: Pure static might generate 3 children that all use JAX differently (false diversity)

---

## Implementation Design

### 1. Generation Flow

```python
def run_iteration_multi_child(
    iteration: int,
    parent: Program,
    num_children: int,
    sampling_mode: str,  # "exploitation" or "exploration"
) -> List[Program]:
    """Generate C diverse children from single parent"""

    children = []
    approach_summaries = []

    # Generate children sequentially with orthogonalization
    for child_idx in range(num_children):
        # Build diversity-aware prompt
        prompt = build_prompt_with_diversity(
            parent=parent,
            previous_siblings=children,
            previous_summaries=approach_summaries,
            child_index=child_idx,
            sampling_mode=sampling_mode,
        )

        # Generate child code
        child_code = await llm_ensemble.generate(prompt)

        # Summarize approach for next child's orthogonalization (hybrid static + LLM)
        approach_summary = await summarize_approach_safe(child_code, llm_ensemble)

        children.append(child_code)
        approach_summaries.append(approach_summary)

    # Evaluate all children in parallel
    results = await parallel_evaluate(children)

    # Select which children to add to database
    selected = select_children(
        results,
        approach_summaries,
        strategy=config.selection_strategy
    )

    return selected
```

### 2. Approach Summarization (Hybrid Static + LLM Analysis)

**Philosophy**: Static analysis extracts **objective facts**, LLM provides **semantic understanding**.

#### Step 1: Static Code Fingerprinting

Extract objective characteristics without interpretation:

```python
from dataclasses import dataclass
import ast
from typing import Set, List, Dict

@dataclass
class CodeFingerprint:
    """Objective facts about code structure"""
    imports: Set[str]              # All imported modules
    function_calls: Set[str]       # Optimization-related function calls
    control_structures: Dict[str, int]  # {loops: 3, recursion: 0, comprehensions: 5}
    code_length: int               # Lines of code

    def to_dict(self) -> dict:
        return {
            "imports": sorted(self.imports),
            "function_calls": sorted(self.function_calls),
            "control_structures": self.control_structures,
            "code_length": self.code_length,
        }

def extract_code_fingerprint(code: str) -> CodeFingerprint:
    """Extract objective code characteristics via AST analysis"""
    tree = ast.parse(code)

    # Extract imports
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)

    # Extract optimization-related function calls
    optimization_calls = set()
    OPTIMIZATION_FUNCTIONS = {
        'jit', 'vmap', 'pmap', 'grad',  # JAX
        'njit', 'vectorize', 'stencil',  # Numba
        'minimize', 'optimize', 'fsolve', 'root',  # scipy.optimize
        'einsum', 'tensordot', 'matmul',  # Array operations
        'compile', 'jit_compile',  # PyTorch
    }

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
```

#### Step 2: LLM-Based Semantic Summary

Use lightweight LLM call to extract semantic meaning:

```python
@dataclass
class ApproachSummary:
    """Complete approach summary combining static + semantic analysis"""
    # Static facts
    fingerprint: CodeFingerprint

    # LLM-generated semantic understanding
    strategy_description: str      # "Hexagonal grid construction with scipy optimization refinement"
    optimization_dimensions: List[str]  # ["Geometric construction", "Numerical refinement"]
    novelty_aspects: List[str]     # ["Uses variable radii", "Hybrid construction + optimization"]

    def __str__(self) -> str:
        return f"{self.strategy_description}\nKey aspects: {', '.join(self.novelty_aspects)}"

async def summarize_approach(code: str, llm_ensemble) -> ApproachSummary:
    """Hybrid approach: static fingerprinting + LLM semantic analysis"""

    # Step 1: Extract objective fingerprint (fast, deterministic)
    fingerprint = extract_code_fingerprint(code)

    # Step 2: LLM semantic analysis (accurate, flexible)
    semantic_prompt = f"""Analyze this code and provide a concise summary of its optimization approach.

CODE:
```python
{code if len(code) < 10000 else code[10000]}  # First 10000 chars to save tokens
{'...(truncated)' if len(code) > 10000 else ''}
```

STATIC ANALYSIS:
- Imports: {', '.join(sorted(fingerprint.imports))}
- Optimization functions used: {', '.join(sorted(fingerprint.function_calls))}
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

    # Use secondary (cheaper) model for summarization
    response = await llm_ensemble.generate_secondary(
        prompt=semantic_prompt,
        temperature=0.3,  # Low temperature for consistency
        max_tokens=300,   # Short response
    )

    # Parse JSON response
    import json
    semantic_data = json.loads(response)

    return ApproachSummary(
        fingerprint=fingerprint,
        strategy_description=semantic_data["strategy_description"],
        optimization_dimensions=semantic_data["optimization_dimensions"],
        novelty_aspects=semantic_data["novelty_aspects"],
    )
```

#### Step 3: Diversity Measurement

Compare two approaches to determine if they're orthogonal:

```python
def calculate_diversity_score(summary1: ApproachSummary, summary2: ApproachSummary) -> float:
    """Calculate diversity between two approaches (0.0 = identical, 1.0 = completely different)"""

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
```

#### Why This Approach Works

**Advantages over pure static analysis**:
1. **Semantic understanding**: LLM captures *what* the code does, not just *what libraries* it uses
2. **Handles novelty**: Novel approaches not in hard-coded categories are still understood
3. **Hybrid strategies**: Correctly identifies multi-faceted approaches (e.g., "JAX + scipy optimization")
4. **Structured output**: JSON format ensures consistency and parseability

**Cost control**:
- Static analysis: Free, instant
- LLM call: One short call per child (~300 tokens output, ~2000 tokens input)
- For 3 children: ~3 LLM calls per iteration (vs 0 in pure static)
- Total cost: ~$0.01 per iteration with GPT-4-mini or equivalent

**Fallback for LLM failure**:
```python
async def summarize_approach_safe(code: str, llm_ensemble) -> ApproachSummary:
    """Wrapper with fallback to static-only analysis if LLM fails"""
    try:
        return await summarize_approach(code, llm_ensemble)
    except Exception as e:
        logger.warning(f"LLM summarization failed: {e}. Using static fallback.")
        fingerprint = extract_code_fingerprint(code)

        # Generate simple summary from fingerprint
        strategy = f"Code using {', '.join(list(fingerprint.imports)[:3])}"
        dimensions = [f"Uses {lib}" for lib in list(fingerprint.imports)[:3]]
        novelty = [f"Contains {count} {struct}"
                   for struct, count in fingerprint.control_structures.items() if count > 0][:3]

        return ApproachSummary(
            fingerprint=fingerprint,
            strategy_description=strategy,
            optimization_dimensions=dimensions,
            novelty_aspects=novelty,
        )
```

### 3. Diversity Prompts

#### **Child 1: Baseline (No Diversity Constraint)**

```markdown
[Standard exploitation/exploration prompt with parent code and metrics]

Your task: Improve this parent program to maximize combined_score.
```

#### **Child 2: Orthogonal to Child 1**

```markdown
DIVERSITY REQUIREMENT:
A sibling solution was already generated. You must explore a DIFFERENT approach.

### Sibling 1 Summary
**Strategy**: {child1.strategy_description}
**Optimization Dimensions**: {', '.join(child1.optimization_dimensions)}
**Novel Aspects**: {', '.join(child1.novelty_aspects)}
**Libraries Used**: {', '.join(child1.fingerprint.imports)}

---

ORTHOGONALITY CONSTRAINTS:
Your solution MUST differ in optimization approach. Specifically:

1. **Different optimization dimension**: Sibling 1 explored {child1.optimization_dimensions}.
   → You should focus on unexplored dimensions (e.g., algorithmic approach, data structure, parallelization strategy)

2. **Avoid same libraries**: Sibling 1 used {child1.fingerprint.imports}.
   → Prefer alternative tools or pure algorithmic improvements

3. **Different core strategy**: Sibling 1's approach was: {child1.strategy_description}
   → Think of a fundamentally different way to solve this problem

EXAMPLES OF ORTHOGONAL DIRECTIONS:
- If sibling used GPU acceleration → Try algorithmic optimization or memory efficiency
- If sibling used numerical optimization → Try geometric construction or heuristic search
- If sibling used JAX → Try Numba, PyTorch, or pure NumPy vectorization

GOAL: Maximize diversity. Your solution should explore a different axis of the optimization space.
```

#### **Child 3+: Orthogonal to All Previous Siblings**

```markdown
DIVERSITY REQUIREMENT:
{N} sibling solutions already generated. Find a NOVEL {N+1}th approach.

### Previous Siblings Summary

{for each sibling i:}
**Sibling {i}**:
- Strategy: {sibling_i.strategy_description}
- Dimensions: {', '.join(sibling_i.optimization_dimensions)}
- Libraries: {', '.join(sibling_i.fingerprint.imports)}

---

ALREADY EXPLORED APPROACHES:
{for each sibling:}
- ✗ {sibling.strategy_description}

ALREADY EXPLORED DIMENSIONS:
{unique_dimensions_across_siblings}

ALREADY USED LIBRARIES:
{unique_libraries_across_siblings}

---

YOUR TASK:
Find the {N+1}th orthogonal approach. Ask yourself:
1. What optimization dimension have we NOT explored yet?
2. What libraries or techniques remain unused?
3. What fundamentally different problem-solving strategy could work?

SUGGESTED UNEXPLORED DIRECTIONS:
{generate_unexplored_suggestions(all_summaries)}  # Dynamic based on what's been tried

GOAL: Maximum diversity from ALL siblings.
Think: "What's the most different way to solve this that we haven't tried?"
```

### 4. Selection Strategies

After generating C children, select which to add to database.

**Design Philosophy**:
- **Common case optimization**: Default config generates 3 children during exploration
- **Auto-select for ≤3**: Skip expensive diversity computation, trust orthogonalization prompts
- **Fallback for >3**: Use diversity-aware selection if experimenting with large batches
- **Always filter by quality**: Never add programs below min_score_threshold

---

#### **Strategy A: Auto-Select All** (Default for ≤3 children)

**Key Insight**: If we only generate a small number of children (≤3), and we explicitly prompted them to be orthogonal, skip expensive diversity checking and just keep all that pass quality threshold.

```python
def select_children_auto(
    results: List[EvaluationResult],
    summaries: List[ApproachSummary],
    config: Config,
) -> List[Program]:
    """Smart selection: auto-select small batches, diversity-check large batches"""

    # Filter by minimum score first
    valid = [
        r for r in results
        if r.metrics.get('combined_score', 0) >= config.min_score_threshold
    ]

    if not valid:
        return []

    # OPTIMIZATION: If ≤3 children total, assume diversity from prompting
    if len(results) <= config.auto_select_threshold:  # Default: 3
        return valid

    # For >3 children, use diversity-aware top-K selection
    return select_top_k_diverse(valid, summaries, config)
```

**Rationale**:
- Orthogonalization prompts already enforce diversity
- Diversity computation overhead not worth it for 2-3 programs
- MAP-Elites pruning handles any redundancy downstream
- Still filters out failed programs (below min_score_threshold)

**When to use**: Default strategy (covers 90% of use cases)

---

#### **Strategy B: Best Only** (Conservative)
```python
def select_best(results: List[EvaluationResult]) -> List[Program]:
    """Keep only highest scoring child"""
    best = max(results, key=lambda r: r.metrics.get('combined_score', 0))
    return [best] if best.metrics.get('combined_score', 0) > 0 else []
```

**When to use:** Exploitation mode (num_children=1), very limited database capacity

---

#### **Strategy C: Top-K Diverse** (For large batches)
```python
def select_top_k(
    results: List[EvaluationResult],
    summaries: List[ApproachSummary],
    k: int = 2,
    min_score: float = 0.5,
    min_diversity: float = 0.3
) -> List[Program]:
    """Keep top K children that meet score + diversity thresholds"""

    # Filter by minimum score
    valid = [r for r in results if r.metrics.get('combined_score', 0) >= min_score]

    if not valid:
        return []

    # Sort by score
    sorted_results = sorted(valid, key=lambda r: r.metrics['combined_score'], reverse=True)

    # Greedy selection with diversity constraint
    selected = [sorted_results[0]]  # Always keep best

    for candidate, candidate_summary in zip(sorted_results[1:], summaries[1:]):
        if len(selected) >= k:
            break

        # Check diversity from all selected using calculate_diversity_score()
        diverse_enough = all(
            calculate_diversity_score(candidate_summary, summaries[i]) >= min_diversity
            for i in range(len(selected))
        )

        if diverse_enough:
            selected.append(candidate)

    return selected
```

**When to use:** If generating >3 children (rare), or for experimentation with large batches

---

#### **Strategy D: Pareto Frontier** (Advanced)
```python
def select_pareto(
    results: List[EvaluationResult],
    summaries: List[ApproachSummary]
) -> List[Program]:
    """Keep non-dominated children (score vs diversity trade-off)"""
    pareto = []

    for i, r1 in enumerate(results):
        dominated = False

        for j, r2 in enumerate(results):
            if i == j:
                continue

            score1 = r1.metrics.get('combined_score', 0)
            score2 = r2.metrics.get('combined_score', 0)

            # Calculate diversity using our diversity score function
            avg_diversity1 = sum(
                calculate_diversity_score(summaries[i], summaries[k])
                for k in range(len(summaries)) if k != i
            ) / max(len(summaries) - 1, 1)

            avg_diversity2 = sum(
                calculate_diversity_score(summaries[j], summaries[k])
                for k in range(len(summaries)) if k != j
            ) / max(len(summaries) - 1, 1)

            # r2 dominates r1 if better in both dimensions (score and diversity)
            if score2 >= score1 and avg_diversity2 >= avg_diversity1 and \
               (score2 > score1 or avg_diversity2 > avg_diversity1):
                dominated = True
                break

        if not dominated:
            pareto.append(results[i])

    return pareto
```

**When to use:** Research mode, want to analyze trade-offs

---

#### Summary: Selection Strategy Decision Flow

```
┌─────────────────────────────────────┐
│ Generated C children from parent     │
└──────────────┬──────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│ Filter by min_score_threshold        │
│ Remove failed/low-scoring programs   │
└──────────────┬───────────────────────┘
               │
               ▼
        ┌──────┴──────┐
        │ How many?   │
        └──────┬──────┘
               │
     ┌─────────┴─────────┐
     │                   │
     ▼                   ▼
┌─────────┐         ┌─────────────┐
│ ≤3 left │         │ >3 left     │
└────┬────┘         └──────┬──────┘
     │                     │
     ▼                     ▼
  ┌──────────────┐    ┌──────────────────┐
  │ AUTO-SELECT  │    │ TOP-K DIVERSE    │
  │ Keep all     │    │ Diversity check  │
  └──────────────┘    └──────────────────┘

Default Config:
  selection_strategy: "auto"
  auto_select_threshold: 3
  num_children_exploration: 3

Result: 90% of iterations use auto-select (fast path)
```

**Key Decision Points**:
1. If `selection_strategy = "best"`: Always keep only highest scorer (ignores auto-select)
2. If `selection_strategy = "auto"`: Use auto-select for ≤3, top-k for >3
3. If `selection_strategy = "top_k"`: Always use diversity checking (even for ≤3)
4. If `selection_strategy = "pareto"`: Always use Pareto frontier

**Recommended**: Use `"auto"` (default) for best efficiency/diversity balance.

---

#### Why Auto-Select Works

**The Core Assumption**: If we explicitly prompt Child2 to be orthogonal to Child1, and Child3 to be orthogonal to both, they will be sufficiently diverse **most of the time**.

**What if prompting fails?** (LLM ignores diversity instruction)
- **Mitigation**: MAP-Elites cell replacement - if 2 children land in same cell, only better one survives
- **Impact**: Minimal - adding 1 redundant program to 1000+ program database is negligible
- **Cost-benefit**: Rare failure case not worth checking every iteration

**What if all children fail?** (score = 0)
- **Handled**: `min_score_threshold` filter catches this (returns empty list)
- **No redundancy added**

**What if 1 child scores high, 2 score low?**
- **Handled**: Threshold filter keeps only the good one
- **Graceful degradation**: Get 1 child instead of 0

**Worst case**: All 3 children pass threshold but are actually similar
- **Probability**: Low (requires both LLM ignoring diversity prompt AND all scoring well AND landing in same MAP-Elites cell)
- **Impact**: 2 extra similar programs in database (MAP-Elites prunes to 1 quickly)
- **Cost saved**: Skipping 3 LLM summarization calls + diversity computation = ~$0.01 + 50ms latency

**Optimization justification**: 99% of the time, prompting works. The 1% failure cost is negligible. The optimization saves time and money on every exploration iteration.

### 5. Integration with Exploration/Exploitation

**Key Insight:** Multi-child makes most sense during **exploration**, not exploitation!

```python
def adaptive_num_children(sampling_mode: str, config: Config) -> int:
    """Determine number of children based on sampling mode"""

    if sampling_mode == "exploitation":
        # Exploitation: Single focused child (refine best solution)
        return 1

    else:  # exploration or weighted
        # Exploration: Multiple diverse children
        return config.num_children_exploration  # Default: 3
```

### 6. Database Impact

**Population Growth:**
```
Traditional (1 child/iter):
  After 100 iters: +100 programs

Multi-child K=3, select Best:
  After 100 iters: +100 programs (same as traditional)

Multi-child K=3, select Top-2:
  After 100 iters: +200 programs (2x growth)
```

**Handling Growth:**
- MAP-Elites: Naturally prunes via cell replacement (only keep best per cell)
- Archive: Fixed size, keeps top N globally
- Islands: May need larger capacity or more aggressive migration

**Only Selected Children Added to Database:**
- Generate C children → Evaluate all → Select best K → Add only K to database
- Rejected children discarded (not stored)
- Reduces database pollution

### 7. Iteration Semantics

**Important:** Iteration counter increments by 1, even if multiple children added.

```python
# Iteration 42
parent = sample_parent()
children = generate_multi_child(parent, num_children=3)  # 3 children generated
results = evaluate_all(children)
selected = select_top_k(results, k=2)  # 2 children selected

for child in selected:
    child.iteration_found = 42  # Both marked as iteration 42
    database.add(child)

# Iteration 43 (next iteration)
```

**Rationale:**
- Logical evolution step = 1 iteration
- Database grows faster, but iteration count stays meaningful
- Checkpoints capture state at iteration N (may have 2K programs if K=2)

---

## Configuration

```yaml
# Multi-child generation settings
multi_child:
  enabled: true

  # Adaptive number of children based on sampling mode
  num_children_exploitation: 1    # Conservative: refine best solution
  num_children_exploration: 3     # Diverse: explore 3 orthogonal approaches

  # Selection strategy
  selection_strategy: "auto"      # Options: "auto" (default), "best", "top_k", "pareto"
  auto_select_threshold: 3        # If ≤N children, auto-select all passing min_score (default: 3)
  top_k: 2                        # Keep top K diverse children (if using "top_k" strategy)
  min_score_threshold: 0.3        # Minimum score to be considered
  min_diversity_threshold: 0.3    # Minimum diversity between selected children (for top_k/pareto)

  # Approach summarization
  use_approach_summarization: true   # Use hybrid static + LLM analysis
  summarization_model: "secondary"   # Use secondary (cheaper) model for summarization
  summarization_max_tokens: 300      # Max tokens for LLM summary
  code_preview_chars: 10000          # Code characters to include in summary prompt
```

---

## Implementation Phases

### Phase 1: Basic Multi-Child ✅ START HERE
**Scope:**
- Generate C children sequentially
- Show previous children's full code in prompt (no summarization)
- Simple selection: Keep all children that pass min_score_threshold
- Works with current codebase

**Files to modify:**
- `openevolve/iteration.py` - Add multi-child generation loop
- `openevolve/prompt/sampler.py` - Add diversity prompt template
- `openevolve/config.py` - Add multi_child config section

**Estimated effort:** 4-6 hours

**Note**: Phase 1 can use simple "keep all passing threshold" selection. This is effectively auto-select without the ≤3 check. Full auto-select logic (with threshold and fallback to top-K) comes in Phase 3.

### Phase 2: Hybrid Approach Summarization
**Scope:**
- Implement `extract_code_fingerprint()` with AST analysis (static)
- Implement `summarize_approach()` with LLM-based semantic analysis
- Add fallback for LLM failures
- Implement diversity measurement functions (`calculate_diversity_score()`)

**Files to modify:**
- `openevolve/utils/code_analysis.py` (new) - Code fingerprinting and summarization
- `openevolve/prompt/sampler.py` - Use summaries in diversity prompts
- `openevolve/llm/ensemble.py` - Add `generate_secondary()` method if needed

**Estimated effort:** 4-5 hours

### Phase 3: Selection Strategies
**Scope:**
- Implement auto-select strategy (default: keep all ≤3 passing threshold)
- Implement top-K diverse selection (for >3 children)
- Implement Pareto frontier selection (optional)
- Add diversity threshold enforcement

**Files to modify:**
- `openevolve/selection.py` (new) - All selection strategy implementations
- `openevolve/iteration.py` - Call appropriate selection strategy based on config
- `openevolve/config.py` - Add selection strategy config options

**Estimated effort:** 3-4 hours

**Priority**: Auto-select is critical (covers 90% of cases), Top-K and Pareto are optional enhancements

### Phase 4: Optimization
**Scope:**
- Parallel LLM generation (concurrent API calls for children)
- Adaptive num_children based on sampling_mode
- Performance tuning

**Files to modify:**
- `openevolve/iteration.py` - Parallel generation
- `openevolve/controller.py` - Adaptive configuration

**Estimated effort:** 4-6 hours

---

## Expected Benefits

1. **Better Sample Efficiency**
   - 3x more approaches explored per iteration
   - Higher chance of finding breakthrough

2. **Escape Local Optima**
   - Orthogonal children explore different regions
   - Reduces risk of getting stuck

3. **Quality-Diversity**
   - With Top-K selection, maintain diverse high-quality solutions
   - Better for MAP-Elites and multi-objective optimization

4. **Synergy with Exploration**
   - Exploitation: 1 focused child (conservative)
   - Exploration: 3 diverse children (aggressive)
   - Adaptive resource allocation

5. **Efficient Selection (Auto-Select Optimization)**
   - For ≤3 children: Skip diversity computation, keep all passing threshold
   - Assumes orthogonalization prompts enforce diversity
   - Saves computation overhead in 90% of cases
   - MAP-Elites downstream pruning handles any redundancy

---

## Potential Risks

1. **API Cost**
   - Code generation: 3x more LLM calls per iteration (3 children vs 1)
   - Summarization: +3 additional lightweight LLM calls (~$0.01/iter with GPT-4-mini)
   - **Total cost increase**: ~4x per exploration iteration
   - **Mitigation**: Use only during exploration (30% of iterations), use cheaper model for summarization

2. **Evaluation Cost**
   - 3x more evaluations per iteration
   - Mitigation: Parallel evaluation, cascade early termination

3. **Database Growth**
   - With Top-K=2, population grows 2x faster
   - Mitigation: MAP-Elites pruning, smaller K for exploitation

4. **Latency**
   - Sequential child generation + summarization adds latency
   - Per iteration: Generate Child1 → Summarize → Generate Child2 → Summarize → Generate Child3
   - **Mitigation**: Parallel LLM calls where possible (summarization can be async)

---

## Next Steps

1. **Review and approve design** ✓
2. **Implement Phase 1** (basic multi-child)
3. **Test on circle packing** (expect diverse geometric approaches)
4. **Measure diversity** (do children actually differ?)
5. **Compare performance** (vs single-child baseline)
6. **Iterate based on results**

---

## References

- Gram-Schmidt Orthogonalization: https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process
- Quality Diversity Algorithms: Pugh et al., "Quality Diversity: A New Frontier for Evolutionary Computation"
- MAP-Elites: Mouret & Clune, "Illuminating the Search Space"
