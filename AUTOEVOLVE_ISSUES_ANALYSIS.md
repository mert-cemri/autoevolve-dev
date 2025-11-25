# AutoEvolve Exploration Issues - Root Cause Analysis

Based on your circle packing experiment results showing:
- **56.2% exploitation regression**
- **51.0% exploration regression**
- **Only 1 breakthrough (iteration 0 - the initial program)**
- **Best program is the initial seed program**

## Critical Issues Identified

### 1. **INSUFFICIENT CONTEXT IN PROMPTS**

#### Problem: Minimal Evolution History
Looking at `sampler.py:_format_evolution_history()` (lines 379-553):
```python
selected_previous = previous_programs[-min(3, len(previous_programs)) :]
```

**Issue**: Only shows the **last 3 attempts**, which is insufficient for understanding:
- What approaches have been tried and failed
- Which algorithmic directions are promising
- Patterns in successful vs failed mutations

**Impact**: LLM has no long-term memory of what works. Each iteration is nearly blind to past failures.

---

#### Problem: Code-Only Context (No Algorithmic Insights)
Top programs shown (sampler.py:458-491):
```python
top_programs_str += top_program_template.format(
    program_number=i + 1,
    score=f"{score:.4f}",
    language=language,
    program_snippet=program_code,  # <-- Just raw code!
    key_features=key_features_str,
)
```

**Issue**: LLM sees raw code but gets NO explanations of:
- **WHY this program performs well**
- **What algorithmic principle makes it effective**
- **What makes it different from other approaches**

For circle packing specifically, the LLM needs to understand:
- "This uses hexagonal lattice → good packing density"
- "This optimizes edge circles separately → handles boundaries better"
- "This uses gradient descent → found local optimum"

**Current state**: LLM must reverse-engineer intent from code, which is unreliable.

---

### 2. **WEAK EXPLORATION/EXPLOITATION GUIDANCE**

#### Problem: Generic, Non-Actionable Guidance
Exploitation prompt (sampler.py:199-214):
```python
### OPTIMIZATION GUIDANCE
- Focus on refinement and incremental improvements
- Preserve the core algorithmic approach
- Look for opportunities to optimize performance bottlenecks
- Consider safer optimizations: vectorization, caching
- Avoid radical restructuring
```

**Issues**:
- No problem-specific guidance
- No awareness of what's been tried
- Vague advice like "optimize bottlenecks" → LLM doesn't know what the bottleneck IS

**Circle Packing Example**: Should say:
```
Current best uses hexagonal grid with radius 0.0483.
Try:
1. Adjusting hexagonal cell spacing (±5%)
2. Optimizing boundary circle positions
3. Adding perturbation to break symmetry near edges
```

---

Exploration prompt (sampler.py:216-232):
```python
### EXPLORATION GUIDANCE
- Consider alternative algorithmic approaches
- Experiment with different libraries, methods
- Don't be constrained by the parent's approach
- Look for opportunities to try fundamentally different algorithms
- Balance creativity with correctness
```

**Issues**:
- TOO generic → LLM defaults to surface-level changes
- No domain knowledge injection
- No suggestion of **which** alternative approaches to try

**Circle Packing Example**: Should suggest:
```
Parent uses hexagonal grid. Explore orthogonal approaches:
1. Spiral packing (Vogel's sunflower pattern)
2. Random initialization + iterative physics simulation
3. Quadtree-based adaptive packing (smaller circles in gaps)
4. Golden ratio based placement (Fibonacci lattice)
5. Gradient-free optimization (CMA-ES, genetic algorithm)
```

---

### 3. **LACK OF SEMANTIC/ALGORITHMIC UNDERSTANDING**

#### Problem: No Approach Summarization for Inspirations
Inspiration programs (sampler.py:555-607) show:
- Full code
- Score
- "Unique features" based on surface analysis (NumPy vs loops, code length)

**Missing**: No semantic summary like:
- "Uses simulated annealing with Metropolis-Hastings acceptance"
- "Implements physics-based force-directed placement"
- "Hierarchical packing: large circles first, fill gaps with small ones"

**Result**: LLM sees many code examples but doesn't understand the **algorithmic diversity**.

---

### 4. **MUTATION BUDGET TOO RESTRICTIVE**

Config shows `initial_lr: 3`, `max_lr: 10` (3-10 line changes).

**Problem**: For exploration, 3-10 line changes often CAN'T implement truly different algorithms.

Examples requiring >10 lines:
- Switching from grid-based to physics-based simulation
- Adding optimization loop (gradient descent, simulated annealing)
- Implementing new geometric construction (Vogel spiral, Fibonacci lattice)

**Current behavior**: LLM forced to make tiny tweaks → can't explore radically different approaches even when prompted to.

---

### 5. **POOR IMPROVEMENT AREA IDENTIFICATION**

Current logic (sampler.py:321-377) only checks:
```python
if current_fitness > prev_fitness:
    msg = "Fitness improved"
elif current_fitness < prev_fitness:
    msg = "Fitness declined"
```

**Missing critical analysis**:
- **Which specific metrics regressed?** (e.g., "edge overlap increased")
- **Trade-off analysis**: "Packing density improved but edge violations increased"
- **Diagnostic hints**: "Parent score 0.65, child 0.45 → likely invalid configuration (negative radii?)"

---

### 6. **NO PROBLEM-SPECIFIC DOMAIN KNOWLEDGE**

System message (config line 32-40) provides domain knowledge:
```yaml
Key geometric insights:
- Circle packings often follow hexagonal patterns
- Maximum density pi/(2*sqrt(3)) ≈ 0.9069
- Edge effects make square packing harder
...
```

**Good!** But this is **static** and never adapted based on:
- What the current best approach uses
- Which geometric principles have been tested
- What the failure modes are

**Should be dynamic**:
```
Your current best (0.945) uses modified hexagonal grid.
You've tried:
✓ Standard hexagonal → 0.91
✓ Hexagonal + edge optimization → 0.945 (current best)
✗ Random + annealing → 0.68 (violated constraints)
✗ Spiral packing → 0.72 (poor edge utilization)

Next directions to explore:
1. Hexagonal grid with variable spacing (adaptive mesh)
2. Two-phase: coarse hex grid + local gradient descent
3. Apollonian gasket approach (recursive circle filling)
```

---

## Recommendations

### Immediate Fixes (High Impact)

1. **Increase Context Window**
   - Show last 10-20 attempts (not 3)
   - Group by approach type: "All hexagonal grid attempts", "All physics-based attempts"

2. **Add Approach Summarization**
   - Use LLM to summarize each program's algorithmic strategy
   - Store summaries in metadata
   - Show summaries instead of/in addition to raw code

3. **Increase Mutation Budget for Exploration**
   ```yaml
   lr_scheduler:
     exploitation_lr: 5      # Small refinements
     exploration_lr: 30      # Allow algorithmic changes
   ```

4. **Add Problem-Specific Guidance Generator**
   - Analyze what's been tried
   - Suggest unexplored directions
   - Inject into exploration prompt dynamically

### Medium-Term Improvements

5. **Semantic Code Analysis**
   - Extract algorithmic features: "uses NumPy optimization", "has nested loop structure", "calls scipy.optimize"
   - Cluster programs by algorithm type
   - Ensure diversity across clusters

6. **Failure Mode Analysis**
   - When child << parent, diagnose why
   - Common patterns: "broke constraints", "introduced numerical instability", "removed critical logic"
   - Feed diagnosis back into next prompt

7. **Multi-Level Context**
   - **Micro**: Last 3 attempts (current behavior)
   - **Meso**: Summary of last 20 attempts by approach
   - **Macro**: Overall evolution strategy summary

### Long-Term Enhancements

8. **Meta-Learning from Evolution History**
   - Track which types of mutations succeed
   - Learn problem-specific heuristics
   - "For this problem, adding optimization loops helps; adding randomness hurts"

9. **Hierarchical Exploration**
   - Level 1: Tweak parameters
   - Level 2: Modify algorithm structure
   - Level 3: Try completely different paradigm
   - Allocate budget across levels

10. **LLM-in-the-Loop Reflection**
    - After N failed attempts, ask LLM: "Why are we stuck? What's missing?"
    - Use response to guide next exploration direction

---

## Specific Fixes for Circle Packing

### Enhanced System Message
```
You are optimizing circle packing in a unit square (26 circles, maximize sum of radii).

CURRENT STATE:
- Best score: 0.945 (target: ~1.0, AlphaEvolve achieved 0.935 normalized)
- Best approach: Modified hexagonal grid with edge optimization

PROBLEM STRUCTURE:
- Constraint: Circles can't overlap, must fit in [0,1]×[0,1]
- Optimization: Maximize Σ radii
- Key challenge: Edge packing (boundary circles waste space)

KNOWN APPROACHES (tried):
✓ Hexagonal grid: 0.91-0.945 (current best family)
✓ Edge optimization: +0.03 improvement
✗ Random placement: too unstable
✗ Uniform grid: poor density (0.85)

UNEXPLORED DIRECTIONS:
1. Adaptive grid (variable spacing near edges)
2. Two-phase: coarse + fine optimization
3. Physics simulation (iterative expansion)
4. Apollonian gasket (recursive filling)
5. Voronoi-based approaches

FOR EXPLORATION: Try approaches from "UNEXPLORED DIRECTIONS"
FOR EXPLOITATION: Refine current hexagonal grid approach
```

### Enhanced Exploration Prompt
```python
if sampling_mode == "exploration":
    unexplored = get_unexplored_approaches(database)
    return f"""
## EXPLORATION MODE - Try New Algorithms

CURRENT BEST uses: {best_approach_summary}

These approaches haven't been tried yet:
{unexplored}

Your task: Implement ONE of these unexplored approaches.
Make significant structural changes (20-50 lines).
Don't just tweak parameters - change the algorithm itself.

Remember: Even if this attempt performs worse initially, it explores
new regions that may lead to breakthroughs in future iterations.
```

---

## Expected Impact

If these fixes are implemented:

**Baseline (Current)**:
- Exploitation: 37.5% improvement rate
- Exploration: 40.8% improvement rate
- Breakthroughs: ~1 (initial program only)

**Expected (After Fixes)**:
- Exploitation: 55-65% improvement rate (better refinement guidance)
- Exploration: 45-55% improvement rate (directed exploration)
- Breakthroughs: 5-10 per 100 iterations (more algorithmic diversity)

**Key metric**: Number of distinct algorithmic approaches tried should increase from ~3-5 to 10-15.

