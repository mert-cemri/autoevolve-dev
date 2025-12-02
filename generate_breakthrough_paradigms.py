#!/usr/bin/env python3
"""
Generate breakthrough paradigms for a given OpenEvolve example.

This script reads the example directory (config, evaluator, initial program, etc.)
and uses GPT-5 to generate a list of relevant breakthrough ideas that are
"100% correct" and "breakthrough directions" for the specific problem.

Output: Clean JSONL file with paradigm ideas.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import openai
import yaml


async def generate_paradigms(
    config_path: str,
    evaluator_path: str,
    initial_program_path: Optional[str] = None,
    api_key: str = None,
    api_base: str = "https://api.openai.com/v1",
    model: str = "gpt-5-mini",
    temperature: float = 0.5,
    output_path: Optional[str] = None,
    best_program_code: Optional[str] = None,
    best_score: float = 0.0,
    previously_tried_ideas: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate breakthrough paradigms using GPT-5.
    
    Args:
        config_path: Path to config.yaml
        evaluator_path: Path to evaluator.py
        initial_program_path: Path to initial_program.py (optional)
        api_key: OpenAI API key
        api_base: API base URL
        model: Model name
        output_path: Output JSONL file path
    """
    print(f"Reading config from {config_path}...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    system_message = config.get('prompt', {}).get('system_message', '')
    
    # Read evaluator
    print(f"Reading evaluator from {evaluator_path}...")
    with open(evaluator_path, 'r') as f:
        evaluator_code = f.read()
    
    # Get program code (prefer best_program_code, fallback to initial_program_path)
    program_code = ""
    program_label = "Current Program"
    
    if best_program_code:
        program_code = best_program_code
        program_label = f"Current Best Program (score: {best_score:.6f})"
    elif initial_program_path and os.path.exists(initial_program_path):
        print(f"Reading initial program from {initial_program_path}...")
        with open(initial_program_path, 'r') as f:
            program_code = f.read()
        program_label = "Current Initial Program"
    
    # Build simple, clean prompt focused on breakthrough insights
    # Add previously tried ideas section if available
    previously_tried_section = ""
    if previously_tried_ideas and len(previously_tried_ideas) > 0:
        # Handle both old format (SUCCESS:/FAILED:/UNCLEAR:) and new format (approach type grouping)
        # Check if it's the new format (contains "## CRITICAL" or approach type headers)
        if any("## CRITICAL" in idea or "Successful Approach Types" in idea for idea in previously_tried_ideas):
            # New format - already formatted with approach types from process_parallel.py
            previously_tried_section = "\n".join(previously_tried_ideas) + "\n"
        else:
            # Old format - parse SUCCESS:/FAILED:/UNCLEAR: prefixes
            successful = [idea for idea in previously_tried_ideas if idea.startswith("SUCCESS:")]
            failed = [idea for idea in previously_tried_ideas if idea.startswith("FAILED:")]
            unclear = [idea for idea in previously_tried_ideas if idea.startswith("UNCLEAR:")]
            
            previously_tried_section = f"""
## CRITICAL: Previously Tried Ideas - CHECK THIS FIRST

**IMPORTANT:** Before generating new ideas, carefully review what was already tried. Do NOT suggest ideas that use the same libraries, functions, or approaches as failed attempts.

### Successful Ideas (worked - note what made them effective):

{chr(10).join(f"- {idea}" for idea in successful) if successful else "- None"}

### Failed Ideas (avoid similar approaches - these did not help):

{chr(10).join(f"- {idea}" for idea in failed) if failed else "- None"}

### Unclear Results (no clear improvement):

{chr(10).join(f"- {idea}" for idea in unclear) if unclear else "- None"}

**CRITICAL REQUIREMENT:** Your new ideas must use DIFFERENT libraries, functions, or techniques than the failed attempts listed above. If an idea uses the same core library/function as a failed attempt, it is NOT acceptable - suggest something genuinely different instead.

**STRICT PROHIBITION:** Do NOT keep suggesting approaches that has already failed. If a library or approach like numpy.argsort has failed many (like 3+) times, do NOT suggest numpy.argsort, numpy.argpartition, or any argsort variant. If scipy.optimize.linprog failed 2+ times, do NOT suggest scipy.optimize.linprog or any linear programming approach. If scipy.optimize.minimize failed 2+ times, do NOT suggest any continuous optimization approach. Learn from failures - they indicate fundamental mismatches.

**Learning from Failures - Understand Root Causes:**
When a technique fails badly (score decreased significantly), understand WHY before suggesting alternatives:
- **Fundamental mismatch:** Wrong problem type (e.g., continuous optimizer on discrete problem, optimization on repair problem) → avoid that entire class of approaches
- **Structural mismatch:** Wrong approach for problem structure (e.g., linear proxy for non-linear objective, multi-stage where single-stage needed) → use approaches that match the actual structure
- **Implementation issues:** If the same library failed multiple times or failed very badly (>10% decrease), it likely indicates a fundamental mismatch, not just implementation - suggest a different class of approaches that address the root cause
- If failures were minor or unclear, the approach might work with better implementation, so try to clearly say how to use it correctly - but prioritize proven successful patterns first

"""
    
    prompt = f"""Analyze this problem and suggest breakthrough ideas that can improve the score.

## Problem Objective:
{system_message}

## Evaluator Code (shows how solution is scored):
```python
{evaluator_code}
```

## {program_label} (needs improvement):
```python
{program_code if program_code else "N/A"}
```

**CRITICAL: ANALYZE THE CURRENT PROGRAM FIRST**
Before suggesting new ideas, carefully analyze the Current Program above:
- What algorithm/approach does it use? (This is what's WORKING - score {best_score:.6f})
- What are its strengths? (Why does it achieve this score?)
- What are its weaknesses? (What limits further improvement?)
- How can you improve it? (How to beat it?)

**IMPORTANT:** The program above is the CURRENT program that needs to be improved. Start by understanding what works, then suggest breakthrough ideas that build on or improve it.

{previously_tried_section}
## CRITICAL: BEFORE GENERATING IDEAS, YOU MUST COMPLETE THIS ANALYSIS

**WHERE TO FIND INFORMATION:**
- **Problem Objective section (above)**: Contains the task description and what needs to be improved or optimized (from config.yaml) - THIS IS THE TASK ITSELF
- **Evaluator Code section (above)**: Shows how solutions are scored, metrics calculated, constraints checked, and data processed (from evaluator.py)
- **Current Program section (above)**: Contains the current program implementation that needs improvement

**STEP 0: Understand the TASK (MOST IMPORTANT - DO THIS FIRST)**

Read the Problem Objective section carefully to understand:
- What is the problem asking you to do?
- What is the goal or objective? (e.g., maximize, minimize, optimize some metric)
- What are the inputs? (what data/objects are provided)
- What are the outputs? (what should the solution produce)
- What needs to be improved or optimized? (what variables/decisions affect the goal)
- What constraints exist? (what conditions must be satisfied)

**CRITICAL:** Also analyze the Current Program section NOW - understand what algorithm it uses and why it achieves score {best_score:.6f}. This is your starting point.

Understand the task first. Then analyze how it's evaluated.

**STEP 1: Analyze the Evaluator Code section**

Read the evaluator code line by line to understand:
- How solutions are scored (what metrics are computed and how)
- What constraints must be satisfied
- How instances/data are processed (sequentially or globally)
- How the task understanding from Step 0 maps to the evaluation

**STEP 2: Identify metrics from Evaluator Code**

From the Evaluator Code section, list:
- What metrics are computed? (e.g., combined_score, accuracy, performance, etc.)
- What is the primary metric?
- What secondary metrics exist?
- How are they calculated?
- If variance or standard deviation is penalized in the combined score, the program needs to perform consistently across different scenarios or inputs.
- How do these metrics relate to the task objective from Step 0?

**STEP 3: Identify constraints from Evaluator Code**

From the Evaluator Code section, list:
- What conditions must be satisfied?
- What validation happens?
- What causes the program to fail?
- What numerical/domain/structural constraints exist?
- How do these constraints relate to the task requirements from Step 0?

**STEP 4: Identify problem structure from Evaluator Code**

From the Evaluator Code section, determine:
- How does the evaluator process instances/data?
  * Sequentially (one after another, comparing with previous instances)?
  * Globally (all instances together, independent processing)?
- **CRITICAL:** What data does your program receive vs what the evaluator uses for scoring? Check function calls carefully - does the evaluator use different data than what your program received (e.g., `workloads[i+1]` when program received `workloads[i]`, or `test_data` when program received `train_data`)? For load balancing/allocation problems, allocation-focused techniques (numpy.percentile, numpy.argpartition, scipy.optimize.linprog, scipy.optimize.linear_sum_assignment) often work better than forecasting approaches.
- **CRITICAL:** How are metrics computed across components? Look for loops, aggregations, and how multiple components (layers, instances, dimensions) are combined in the final score. Are metrics computed independently per component then aggregated, or jointly across all components? This determines whether to optimize components independently or together.
- Do instances depend on previous instances (sequential dependencies)?
- **CRITICAL:** If the evaluator processes items in a sequence and the score depends on the order, analyze WHY order matters: What creates dependencies between items? (conflicts, constraints, precedence rules). Can items execute in parallel if they don't conflict? This reveals the dependency structure (graph/DAG) that determines optimal ordering.
- What are the decision variables (what you're optimizing from Step 0)?
  * Are they DISCRETE (assignments, selections, discrete choices, integers)?
  * Are they CONTINUOUS (real-valued optimization, function minimization)?
- How does this structure relate to the task from Step 0?

**STEP 5: Determine appropriate approach**

Based on your understanding of the task (Step 0) and analysis of the Evaluator Code (Steps 1-4):
- What approach matches the processing pattern?
  * Sequential processing → per-instance dynamic approaches (NOT static global optimization)
  * Global processing → global optimization approaches
- What approach matches the problem type?
  * **If Step 4 found dependencies/constraints between decisions (discrete with dependencies - CHECK THIS FIRST):** analyze ALL dependencies upfront (not greedy/myopic), build explicit dependency graph/DAG from conflict/constraint analysis, use topological sort (e.g., scipy.sparse.csgraph.topological_sort) to respect dependencies, and minimize critical path (longest dependency chain) through the graph. This is the PRIMARY approach when order matters due to dependencies.
  * Discrete variables (without dependencies) → discrete heuristics (greedy, local search, swaps), scipy.optimize.linprog for linear assignment/constraints, scipy.optimize.linear_sum_assignment for one-to-one assignment, or numpy.percentile for robust allocation/load balancing. **CRITICAL:** Do NOT use scipy.optimize.minimize for discrete problems - continuous optimizers cannot handle discrete constraint violations properly. However, scipy.optimize.linprog IS allowed for discrete assignment problems with linear constraints. **Note:** If order matters, check for dependencies first (see above).
  * Continuous variables with constraints → **PREFER scipy.optimize.minimize** with constraint-handling methods (optimizes all variables together, most reliable). **Alternative approaches (if done correctly):** Geometric approaches (e.g., scipy.spatial.Voronoi, scipy.spatial.cKDTree) or reformulations (e.g., fix centers deterministically, then optimize radii with scipy.optimize.linprog) can work. **CRITICAL:** Do NOT use multi-stage optimization - do NOT call one function then optimize its output. Deterministic setup code (e.g., placing centers, computing geometry) followed by a single optimization call (e.g., linprog, minimize) is allowed.
  * Continuous variables without constraints → scipy.optimize.minimize, geometric structures, or spatial queries are all valid options.
- Both dimensions must be considered: match both processing pattern AND problem type
- The approach must solve the task from Step 0 effectively

**STEP 6: Identify improvement opportunities**

Based on your task understanding (Step 0) and analysis (Steps 1-5):
- What would increase each metric (from Step 2) and achieve the task goal (from Step 0)?
- What would satisfy constraints better (from Step 3) while meeting task requirements (from Step 0)?
- **CRITICAL:** Based on Step 4 analysis: If metrics are computed jointly across components, optimize all components together, not independently. If the evaluator uses different data than what your program receives, consider whether better allocation algorithms can improve the score without forecasting. Forecasting is complex and error-prone - prioritize simple, reliable allocation improvements first.
- **CRITICAL:** Review the Current Program section - if it uses graph/network structures (e.g., NetworkX, graph algorithms, nodes/edges), consider graph-based optimization approaches that exploit the graph structure effectively. If Current Program doesn't use graph structures, ignore this guidance.
- **CRITICAL:** If the evaluator reveals dependency/conflict structure through sequential processing (from Step 4 analysis): analyze all conflicts/dependencies upfront (not greedy/myopic), build dependency graph from conflict analysis, find critical path (longest dependency chain), and order items to minimize dependency chain length while exploiting parallelism (group non-conflicting items that can execute simultaneously). For sophisticated global ordering problems, consider pairwise preference analysis (evaluate cost([i,j]) vs cost([j,i]) for all pairs) and spectral ranking (numpy.linalg.eig on preference matrix to extract global ordering via top eigenvector, then argsort to get initial permutation) - these are effective but not required for all dependency problems.
- **CRITICAL:** If the problem involves broadcasting/multicasting from a single source to multiple destinations (from Step 0 and Step 4 analysis), and the evaluator measures aggregate cost across destinations while the Current Program uses graph structures: this is a multicast/broadcast problem. See the "Proven effective techniques" section below for specific graph-based multicast approaches. This guidance only applies to multicast/broadcast problems with graph structures - ignore for other problem types.
- If the evaluator measures repair quality or compares outputs to ground truth, and the problem involves structural relationships or constraints (e.g., symmetry, conservation, consistency), use these relationships to detect violations and infer correct values from consistent parts of the data.
- What library techniques apply to this problem type and task? Check the Current Program section for available libraries, or use standard scientific libraries (numpy, scipy.*, pandas) if Current Program doesn't use specific libraries.

## Task

Generate 2-3 breakthrough ideas of DIFFERENT TYPES that can improve the score.

**IMPORTANT: Consider proven effective techniques:**
- **If the evaluator measures repair quality or compares outputs to ground truth (CRITICAL - CHECK THIS FIRST):** For repair problems (NOT optimization problems), use heuristic/rule-based repair using structural relationships and invariants. **HOW TO IDENTIFY:** If the evaluator contains functions like `calculate_*_repair_quality`, `calculate_*_repair_accuracy`, `calculate_status_repair_quality`, or compares outputs to `ground_truth`, this is a repair problem. **REPAIR APPROACH:** **CRITICAL: Each repair paradigm MUST include ALL three steps:** (1) **DETECT violations** by checking structural relationships/invariants (e.g., symmetry, conservation, consistency) against thresholds. (2) **CORRECT violations** using simple heuristics (e.g., averaging, copying, zeroing, proportional scaling) based on structural relationships. (3) **CALCULATE confidence** from agreement between signals/measurements (high when signals agree, low when they conflict). **A paradigm that only does one step (e.g., only confidence or only detection) is INCOMPLETE and cannot be implemented standalone.** **CRITICAL PROHIBITION:** Do NOT use ANY optimization functions for repair problems - they over-constrain, fail, and cause regression. This includes: scipy.optimize.minimize, scipy.optimize.least_squares, scipy.optimize.linprog, scipy.optimize.nnls, scipy.sparse.linalg.spsolve, numpy.linalg.lstsq, numpy.linalg.solve, or ANY other optimization/least-squares solver. Repair = detect violations + fix with heuristics, NOT optimization. This is the PRIMARY approach for repair problems.
- **If your Step 4 analysis found dependencies/conflicts between decisions (CRITICAL - CHECK THIS):** For problems where order matters due to dependencies/conflicts, if the evaluator processes items sequentially and score depends on order, this indicates dependencies exist. Analyze dependency structure from evaluator logic, build dependency graph/DAG from conflict/constraint analysis, use topological sort with critical path optimization (e.g., scipy.sparse.csgraph.topological_sort), and exploit parallelism by grouping non-conflicting items that can execute simultaneously. For sophisticated global ordering problems, consider pairwise preference ranking (evaluate all pairs [i,j] vs [j,i] to build preference matrix) and spectral ranking (numpy.linalg.eig or scipy.sparse.linalg.eigs on preference matrix to get global ordering signal via top eigenvector, then argsort to get permutation) - these are effective but not required for all dependency problems. This is the PRIMARY approach for dependency-based ordering problems.
- **If the problem involves broadcasting/multicasting from a single source to multiple destinations (CRITICAL - CHECK THIS):** For multicast/broadcast problems where the evaluator measures aggregate cost across destinations and the Current Program uses graph structures (NetworkX), use graph-based multicast approaches: networkx.algorithms.approximation.steinertree.steiner_tree to find shared multicast trees that minimize aggregate cost by maximizing edge reuse. **CRITICAL:** After building the steiner tree, use shortest_simple_paths on the TREE subgraph (not the original graph) to find alternative paths - this preserves edge sharing. Only fallback to the original graph if the tree fails. Alternative approaches: networkx.algorithms.flow.min_cost_flow/network_simplex for global minimum-cost flow optimization. **IMPORTANT:** If previous attempts with scipy.optimize.linprog failed for this problem type (check feedback), avoid linprog and use the graph-based approaches above instead. This guidance only applies to multicast/broadcast problems with graph structures - ignore for other problem types (e.g., continuous optimization problems like circle packing still use scipy.optimize.minimize).
- For continuous optimization with constraints: **PREFER scipy.optimize.minimize** with constraint-handling methods to solve the problem directly (optimizes all variables together, most reliable). Key: optimize all variables together, multiple initial guesses, feasible starting point, flat array structure, clear constraint formulation. **Alternative approaches:** Geometric approaches (e.g., scipy.spatial.Voronoi for packing problems) or reformulations (e.g., fix some variables deterministically, then optimize remaining variables with scipy.optimize.linprog) can work. **CRITICAL:** Do NOT use multi-stage optimization - do NOT call one function then optimize its output. Deterministic setup code (e.g., placing centers, computing geometry) followed by a single optimization call (e.g., linprog, minimize) is allowed. **Note:** Use `minimize` to solve the problem itself, NOT to tune parameters for another function.
- For robust filtering/noise reduction: use methods that handle outliers better than mean-based (e.g., median or percentile-based statistics, not simple averages). Use filtering functions directly (e.g., scipy.signal.medfilt) - do NOT use scipy.optimize.minimize to tune filter parameters.
- For performance-critical operations: numpy vectorization (broadcasting, vectorized operations) instead of Python loops
- For sequential/streaming/query data: per-instance processing with efficient data structures (numpy arrays, pandas operations, vectorized operations), avoid global state dependencies. **CRITICAL:** For simple ordering/sequencing problems (e.g., column ordering, row ordering), prefer simple sorting/argsort operations (numpy.argsort, pandas operations) over complex graph algorithms (TSP, shortest path). For sophisticated ordering problems where prefix-aware greedy or global ranking is needed: consider numpy.argsort with multi-criteria keys, spectral ranking (numpy.linalg.eig on similarity/preference matrices to extract global ordering via top eigenvector, then argsort), or pandas.DataFrame.groupby for signature-based caching/grouping. Complex graph algorithms are only appropriate when the problem structure explicitly requires graph-based optimization (e.g., network routing, dependency graphs with cycles).
- For discrete assignment problems (without dependencies): greedy heuristics, local search, scipy.optimize.linprog for linear constraints, or scipy.optimize.linear_sum_assignment for one-to-one assignment (Hungarian algorithm). For load balancing/allocation problems where you need to distribute items across slots to minimize maximum load: **PRIORITIZE** `numpy.argsort` (Largest-Remainder apportionment - highest success rate), `numpy.argpartition` (D'Hondt quotient-based - second highest), `numpy.percentile` (robust thresholds), `scipy.optimize.linear_sum_assignment` (optimal assignment). Alternative: `scipy.optimize.linprog` (can work but requires careful formulation - mixed results). **CRITICAL:** Do NOT use scipy.optimize.minimize - continuous optimizers cannot handle discrete constraint violations properly. **Note:** If order matters due to dependencies, use dependency graph approach above instead.
- For discrete optimization with objectives: evaluate the PROSPECTIVE objective (future state after placement, not just current state) after each choice. For MAX/MIN objectives, evaluate the MAX/MIN across all components after each placement. **CRITICAL:** For non-linear objectives (e.g., ratios), evaluate the FULL ratio directly (numerator/denominator), NOT just the numerator. Do NOT use linear programming as a proxy for ratio objectives - linear proxies optimize only the numerator and miss the actual ratio optimization. Use direct ratio evaluation: compute the actual ratio after each placement and choose the placement that minimizes/maximizes the ratio directly. **For MIN-MAX ratio objectives:** Consider binary search on the target max value, then use greedy placement (order items by priority using numpy.argsort, then place each item to minimize the resulting max ratio) to check feasibility. Then refine with local improvements (swaps/moves using itertools.combinations or pairwise swaps).

**LIBRARIES TO USE:**
- Check the Current Program section above - you may use any libraries that are already imported/used there ✅
- If Current Program doesn't use specific libraries, use standard scientific libraries: numpy, scipy.*, pandas (if DataFrames are used) ✅
- Available scipy.* submodules include: optimization (minimize with constraint-handling methods, linprog), spatial algorithms, signal processing, statistical functions, and others
- Choose libraries based on your analysis of the problem structure and task requirements
- **Effective techniques to consider:**
  * scipy.optimize.minimize with constraint-handling methods for constrained continuous optimization
  * scipy.signal filtering (medfilt, savgol_filter, wiener) and numpy statistical functions (median/percentile-based) for robust filtering and noise reduction
  * numpy vectorization and linear algebra operations (einsum, matrix operations, numpy.linalg.eig for spectral ranking) for performance-critical operations
  * numpy.argsort for ordering/sequencing problems (simple ordering, prefix-aware greedy, multi-criteria sorting) and for load balancing/allocation (Largest-Remainder apportionment - highest success rate)
  * pandas.DataFrame.groupby for signature-based caching/grouping in data processing problems
  * scipy.optimize.linprog for linear programming
  * scipy.optimize.linear_sum_assignment for one-to-one assignment problems (Hungarian algorithm)
  * numpy.percentile for robust threshold-based allocation and load balancing
  * numpy.argpartition for batch selection of top-K quotients and for load balancing/allocation (D'Hondt quotient-based - second highest success rate)
  * Binary search on target values + greedy placement for MIN-MAX ratio objectives
  * itertools.combinations for pairwise swaps and local search improvements
- STRICTLY AVOID: DEAP, genetic algorithm libraries, domain-specific complex libraries, custom research algorithms, or any library requiring `pip install` beyond what's already in Current Program ❌
- **IMPORTANT:** Check the Current Program section first - if it already uses pytorch, tensorflow, scikit-learn, or other ML libraries, you MAY use them. Otherwise, prefer standard scientific libraries (numpy, scipy.*, pandas). Do NOT suggest libraries that require additional installation beyond what's already available in Current Program.

**GUIDANCE FOR EFFECTIVE IDEAS:**
- Prefer straightforward approaches that can be implemented clearly and correctly
- **CRITICAL: Each idea MUST be a single-function library call** - Do NOT suggest multi-stage processing (e.g., "call A then call B" or "preprocess then filter"). Use ONE function only.
- **CRITICAL: MULTI-STAGE OPTIMIZATION IS FORBIDDEN** - Do NOT call one function then optimize its output. Deterministic setup code (e.g., placing centers, computing geometry) followed by a single optimization call (e.g., linprog, minimize) is allowed. What's forbidden: calling a function (e.g., Voronoi, filter) then using optimization (e.g., minimize) to tune or optimize that function's output.
- **CRITICAL: Simple direct optimization often beats complex multi-step when constraints are tight. Avoid adding complexity to working simple solutions - find ideas and complementary approaches that can work best.**
- **CRITICAL: scipy.optimize.minimize usage rules:**
  * ✅ CORRECT: Use `scipy.optimize.minimize` to solve the problem directly (e.g., optimize circle positions, minimize objective function) - this IS the solution
  * ❌ WRONG: Do NOT use `scipy.optimize.minimize` for hyperparameter tuning, offline optimization, or to find parameters for another function - this is multi-stage
  * ❌ WRONG: Do NOT use `scipy.optimize.minimize` to optimize output signal/data vectors directly - use standard library functions instead
  * Example: For signal filtering, use `scipy.signal.medfilt` directly - do NOT use `minimize` to tune filter parameters or optimize filtered output
- Straightforward implementations are more reliable and easier to verify
- Ensure output format matches evaluator requirements
- Avoid unnecessary complexity - focus on what directly improves the score
- **CRITICAL: Match approach to problem structure (from Steps 4-5):**
  * Match both processing pattern (sequential/global) AND problem type (discrete/continuous)
  * **FOR CONTINUOUS WITH CONSTRAINTS:** PREFER scipy.optimize.minimize to solve the problem directly (optimizes all variables together, most reliable). Alternative approaches (geometric structures or reformulations) can work. **CRITICAL:** Do NOT use multi-stage optimization - do NOT call one function then optimize its output. Deterministic setup code followed by a single optimization call is allowed.
  * **FOR DISCRETE PROBLEMS:** Use discrete heuristics (greedy, local search), scipy.optimize.linprog for linear assignment/constraints, scipy.optimize.linear_sum_assignment for one-to-one assignment, or numpy.percentile for robust allocation/load balancing. Do NOT use scipy.optimize.minimize - continuous optimizers cannot handle discrete constraint violations properly.
  * **FOR DATA PROCESSING:** **CRITICAL:** Use simpel approaches first, such as scipy.signal.* function directly (e.g., scipy.signal.savgol_filter, scipy.signal.wiener, scipy.signal.medfilt). **What's FORBIDDEN:** Too much complex multi-stage processing (do NOT call one function then another, do NOT do preprocessing then filtering). Also FORBIDDEN: Multi-stage OPTIMIZATION - do NOT call a function then use scipy.optimize.minimize to tune or optimize that function's output. Do NOT use scipy.optimize.minimize for hyperparameter tuning or to optimize output signals directly.
- Review the Current Program section. Check if the current approach matches the processing pattern and problem type you identified.
- If it matches: refine it. If not: replace it.
- Consider methods that identify structural patterns or boundaries in data. Process each segment appropriately instead of uniform processing.
- When reviewing successful ideas, analyze what TYPE of approach worked and consider similar patterns. **CRITICAL:** If breakthrough patterns are known (e.g., from best_program.py or successful runs), prioritize approaches that match these proven patterns. Breakthrough patterns have demonstrated significant gains - matching them increases the likelihood of achieving similar breakthroughs. **When an approach succeeds, think: what principle made it work? Learn and try to think of better ideas, don't just add unnecessary complexity.**

**DIVERSITY REQUIREMENT**

Before generating ideas, explicitly think:
- Idea 1: [Type A - e.g., algorithmic refinement or library-based approach]
- Idea 2: [Type B - e.g., structural change or processing pattern improvement - DIFFERENT from A]
- Idea 3: [Type C - e.g., different technique or optimization method - DIFFERENT from A and B]

Verify: Are these DIFFERENT types? NOT variations of the same approach.

Each idea must:
- Use DIFFERENT libraries/techniques than failed attempts
- Target DIFFERENT metrics/aspects from the evaluator
- Be independently implementable
- Prefer clear implementations (different ≠ more complex - algorithms are welcome if they are clearly implementable)

**BE SPECIFIC AND ACTIONABLE**

Your ideas must be implementation-focused and concise:
- Not vague: "Try optimization" ❌
- But specific: "Use [STANDARD_LIBRARY].[FUNCTION] with [METHOD] method" ✅
- Include exact library names, function names, methods, parameters
- Provide step-by-step and clear implementation guide
- Include exact code structure, function calls, constraints, and syntax where helpful
- Focus on core logic that implements the idea correctly
- Avoid verbose implementations - keep code clean and well-structured
- Target improving metrics from evaluator analysis
- Be implementable correctly with minimal custom logic
- Handle edge cases and avoid errors/warnings

## Example of Good Paradigm Structure (for reference):

```json
{{
  "idea": "Use [STANDARD_LIBRARY].[FUNCTION] with [METHOD]",
  "description": "Apply [LIBRARY].[FUNCTION] directly to [DATA_STRUCTURE]. Use [METHOD] method with parameters [PARAMETERS]. This addresses [METRIC_FROM_EVALUATOR] by [HOW_IT_HELPS]. Ensure output format matches evaluator requirements.",
  "what_to_optimize": "[METRIC_FROM_EVALUATOR]",
  "cautions": "[KEY_IMPLEMENTATION_DETAILS]",
  "approach_type": "[LIBRARY].[FUNCTION]"
}}
```

This example shows the structure needed. Placeholders like [METRIC_FROM_EVALUATOR] mean you MUST complete Steps 0-6 first. Do NOT use generic placeholders in your actual ideas - fill them with specific details from your analysis.

## Output Format

Return a JSON array. Each idea should have:
- `idea`: Clear, direct idea with library/technique name (e.g., "Use scipy.optimize.minimize with [METHOD]" or "Use scipy.[SUBMODULE].[FUNCTION]")
- `description`: Detailed implementation guide (5-10 sentences) with exact library names, methods, code structure, function calls, parameters
- `what_to_optimize`: What metrics/areas to focus on to improve the score (from evaluator analysis)
- `cautions`: Important implementation details to watch out for
- `approach_type`: **CRITICAL:** Must be exact "[LIBRARY].[FUNCTION]" format (e.g., "scipy.optimize.minimize", "scipy.signal.medfilt", "numpy.argsort"). **DO NOT use "Other"** - use exact library function name. This is used for tracking.

Complete ALL analysis steps (Steps 0-6), review proven techniques above, follow guidance, ensure diversity, and generate ideas that match the problem structure. Return ONLY the JSON array, no other text."""

    # Ensure we're using OpenAI API (not Gemini) - always use OpenAI for this script
    if "generativelanguage.googleapis.com" in api_base:
        print("WARNING: Detected Gemini API base URL. Switching to OpenAI API base URL.")
        api_base = "https://api.openai.com/v1"
    
    # Initialize OpenAI client
    # Increased timeout for GPT-5 models with thinking tokens (can take 10+ minutes)
    client = openai.OpenAI(
        api_key=api_key,
        base_url=api_base,
        timeout=900,  # 15 minutes - GPT-5 with thinking tokens needs more time
    )
    
    print(f"Calling {model} to generate paradigms...")
    
    # Call GPT-5 (gpt-5 has different parameter requirements)
    create_kwargs = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are an expert researcher. Think carefully and deeply. Analyze the problem thoroughly, understand the evaluation metric by reading the evaluator code, and suggest useful ideas that are correct, actionable, and will actually help improve the solution."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
    }
    
    # gpt-5-mini supports custom temperature, other gpt-5 models use default 1.0
    # Don't cap max_tokens/max_completion_tokens - let the model use as many tokens as needed
    # (including thinking tokens for reasoning models)
    if model == "gpt-5-mini" or not model.startswith("gpt-5"):
        create_kwargs["temperature"] = temperature  # Use provided temperature
    # Note: Other gpt-5 models (not gpt-5-mini) use default temperature of 1.0
    
    response = client.chat.completions.create(**create_kwargs)
    
    response_text = response.choices[0].message.content.strip()
    
    # Handle empty response
    if not response_text:
        error_msg = "Empty response from LLM"
        print(f"ERROR: {error_msg}")
        raise ValueError(error_msg)
    
    # Parse JSON from response
    # Try to extract JSON if wrapped in markdown code blocks
    if "```json" in response_text:
        response_text = response_text.split("```json")[1].split("```")[0].strip()
    elif "```" in response_text:
        response_text = response_text.split("```")[1].split("```")[0].strip()
    
    # Remove any leading/trailing whitespace or newlines
    response_text = response_text.strip()
    
    try:
        paradigms = json.loads(response_text)
    except json.JSONDecodeError as e:
        error_msg = f"Failed to parse JSON response: {e}"
        print(f"ERROR: {error_msg}")
        print(f"Response text (first 500 chars):\n{response_text[:500]}")
        print(f"\nFull response length: {len(response_text)} chars")
        raise ValueError(error_msg)
    
    if not isinstance(paradigms, list):
        error_msg = f"Expected list, got {type(paradigms)}"
        print(f"ERROR: {error_msg}")
        raise ValueError(error_msg)
    
    # Write to JSONL file if output_path provided
    if output_path:
        print(f"Writing {len(paradigms)} paradigms to {output_path}...")
        with open(output_path, 'w') as f:
            for paradigm in paradigms:
                f.write(json.dumps(paradigm) + '\n')
        print(f"\n✅ Successfully generated {len(paradigms)} paradigms!")
        print(f"📄 Output: {output_path}\n")
        
        # Print summary
        print("Generated Ideas:")
        print("=" * 80)
        for i, p in enumerate(paradigms, 1):
            print(f"\n{i}. {p.get('idea', 'unnamed')}")
            print(f"   Description: {p.get('description', 'N/A')}")
            print(f"   Optimize: {p.get('what_to_optimize', 'N/A')}")
            print(f"   Cautions: {p.get('cautions', 'N/A')}")
    
    # Return paradigms list for programmatic use
    return paradigms


def main():
    parser = argparse.ArgumentParser(
        description="Generate breakthrough paradigms for an OpenEvolve example"
    )
    parser.add_argument(
        "example_dir",
        type=str,
        help="Path to example directory (e.g., examples/circle_packing)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Config file name (default: config.yaml)"
    )
    parser.add_argument(
        "--evaluator",
        type=str,
        default="evaluator.py",
        help="Evaluator file name (default: evaluator.py)"
    )
    parser.add_argument(
        "--initial-program",
        type=str,
        default="initial_program.py",
        help="Initial program file name (default: initial_program.py)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default="https://api.openai.com/v1",
        help="API base URL (default: https://api.openai.com/v1)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5-mini",
        help="Model name (default: gpt-5-mini)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="breakthrough_paradigms.jsonl",
        help="Output JSONL file path (default: breakthrough_paradigms.jsonl)"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    example_dir = Path(args.example_dir)
    config_path = example_dir / args.config
    evaluator_path = example_dir / args.evaluator
    initial_program_path = example_dir / args.initial_program if args.initial_program else None
    
    # Check files exist
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)
    
    if not evaluator_path.exists():
        print(f"ERROR: Evaluator file not found: {evaluator_path}")
        sys.exit(1)
    
    # Get API key - hardcoded OpenAI API key (can be overridden via --api-key or OPENAI_API_KEY env var)
    api_key = args.api_key or os.getenv("OPENAI_API_KEY") or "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"
    
    # Ensure we're using OpenAI API base URL (not Gemini)
    api_base = args.api_base or "https://api.openai.com/v1"
    if "generativelanguage.googleapis.com" in api_base:
        print("WARNING: Detected Gemini API base URL. Switching to OpenAI API base URL.")
        api_base = "https://api.openai.com/v1"
    
    # Run async function
    asyncio.run(generate_paradigms(
        config_path=str(config_path),
        evaluator_path=str(evaluator_path),
        initial_program_path=str(initial_program_path) if initial_program_path and initial_program_path.exists() else None,
        api_key=api_key,
        api_base=args.api_base,
        model=args.model,
        output_path=args.output,
    ))


if __name__ == "__main__":
    main()