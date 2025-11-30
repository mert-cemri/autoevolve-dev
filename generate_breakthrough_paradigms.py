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
    model: str = "gpt-4o-mini",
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

"""
    
    prompt = f"""Analyze this optimization problem and suggest breakthrough ideas that can improve the score.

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

IMPORTANT: The program above is the CURRENT program that needs to be improved. Analyze it carefully and suggest breakthrough ideas to improve it.

{previously_tried_section}
## CRITICAL: BEFORE GENERATING IDEAS, YOU MUST COMPLETE THIS ANALYSIS

**WHERE TO FIND INFORMATION:**
- **Problem Objective section (above)**: Contains the task description and what needs to be optimized (from config.yaml) - THIS IS THE TASK ITSELF
- **Evaluator Code section (above)**: Shows how solutions are scored, metrics calculated, constraints checked, and data processed (from evaluator.py)
- **Current Program section (above)**: Contains the current program implementation that needs improvement

**STEP 0: Understand the TASK (MOST IMPORTANT - DO THIS FIRST)**

Read the Problem Objective section carefully to understand:
- What is the problem asking you to do?
- What is the goal or objective? (e.g., maximize, minimize, optimize some metric)
- What are the inputs? (what data/objects are provided)
- What are the outputs? (what should the solution produce)
- What needs to be optimized? (what variables/decisions affect the goal)
- What constraints exist? (what conditions must be satisfied)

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
  * Discrete variables → discrete heuristics (greedy, local search, swaps). **CRITICAL:** Do NOT use scipy.optimize functions - they break constraints.
  * Continuous variables with constraints → **ONLY scipy.optimize.minimize** with constraint-handling methods. **CRITICAL:** Do NOT use geometric structures, analytical solutions, or greedy placement - they cannot satisfy constraints.
  * Continuous variables without constraints → scipy.optimize.minimize, geometric structures, or spatial queries are all valid options.
- Both dimensions must be considered: match both processing pattern AND problem type
- The approach must solve the task from Step 0 effectively

**STEP 6: Identify optimization opportunities**

Based on your task understanding (Step 0) and analysis (Steps 1-5):
- What would increase each metric (from Step 2) and achieve the task goal (from Step 0)?
- What would satisfy constraints better (from Step 3) while meeting task requirements (from Step 0)?
- What standard library techniques apply to this problem type and task?
- Standard scientific libraries (numpy, scipy.*, etc.) are available

## Task

Generate 2-3 breakthrough ideas of DIFFERENT TYPES that can improve the score.

**IMPORTANT: Consider proven effective techniques:**
- For continuous optimization with constraints: scipy.optimize.minimize with constraint-handling methods to solve the problem directly. Key: optimize all variables together, multiple initial guesses, feasible starting point, flat array structure, clear constraint formulation. **Note:** Use `minimize` to solve the problem itself, NOT to tune parameters for another function.
- For robust filtering/noise reduction: use methods that handle outliers better than mean-based (e.g., median or percentile-based statistics, not simple averages). Use filtering functions directly (e.g., scipy.signal.medfilt) - do NOT use scipy.optimize.minimize to tune filter parameters.
- For performance-critical operations: numpy vectorization (broadcasting, vectorized operations) instead of Python loops
- For sequential/streaming/query data: per-instance processing with efficient data structures (numpy arrays, pandas operations, vectorized operations), avoid global state dependencies
- For discrete assignment problems: greedy heuristics, local search, or scipy.optimize.linprog for linear constraints. **CRITICAL:** Do NOT use scipy.optimize.minimize - it breaks constraints.
- For discrete optimization with objectives: evaluate full objective after each choice (consider future state, not just immediate effect). Then refine with local improvements (swaps/moves). Use numpy/scipy for efficiency.

**GUIDANCE FOR EFFECTIVE IDEAS:**
- Prefer straightforward approaches that can be implemented clearly and correctly
- Prefer single-function library calls over multi-stage custom algorithms
- **CRITICAL: MULTI-STAGE IS FORBIDDEN** - Use ONE single function call only. Do NOT call one function then process its output with another.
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
  * **FOR CONTINUOUS WITH CONSTRAINTS:** ONLY scipy.optimize.minimize to solve the problem directly - do NOT use geometric structures, analytical solutions, or greedy placement
  * **FOR DISCRETE PROBLEMS:** ONLY discrete heuristics - do NOT use scipy.optimize functions
  * **FOR DATA PROCESSING:** Single function calls only (e.g., scipy.signal.* filters) - do NOT use scipy.optimize.minimize for hyperparameter tuning or to optimize output signals directly
- Review the Current Program section. Check if the current approach matches the processing pattern and problem type you identified.
- If it matches: refine it. If not: replace it.
- Consider methods that identify structural patterns or boundaries in data. Process each segment appropriately instead of uniform processing.
- When reviewing successful ideas, analyze what TYPE of approach worked and consider similar patterns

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
- Prefer straightforward implementations (different ≠ more complex)

**BE SPECIFIC AND ACTIONABLE**

Your ideas must be implementation-focused:
- Not vague: "Try optimization" ❌
- But specific: "Use [STANDARD_LIBRARY].[FUNCTION] with [METHOD] method" ✅
- Include exact library names, function names, methods, parameters
- Provide step-by-step implementation guidance
- Include exact code structure and syntax where helpful

**Keep implementation concise**
- Focus on core logic that implements the idea correctly
- Avoid verbose implementations
- Keep code clean and well-structured

**STANDARD LIBRARIES ONLY:**
- ONLY use libraries that come with Python's standard scientific stack: numpy, scipy.*, pandas (if DataFrames are used) ✅
- These are STANDARD and available in any Python scientific environment
- Available scipy.* submodules include: optimization (minimize with constraint-handling methods, linprog), spatial algorithms, signal processing, statistical functions, and others
- Choose libraries based on your analysis of the problem structure and task requirements
- **Effective techniques to consider:**
  * scipy.optimize.minimize with constraint-handling methods for constrained continuous optimization
  * scipy.signal filtering and numpy statistical functions (median/percentile-based) for robust filtering
  * numpy vectorization for performance-critical operations
  * scipy.optimize.linprog for linear programming
- STRICTLY AVOID: DEAP, genetic algorithm libraries, machine learning libraries (scikit-learn, tensorflow, pytorch), domain-specific complex libraries, custom research algorithms, or any library requiring `pip install` beyond numpy/scipy ❌
- These are the ONLY standard scientific libraries guaranteed to be available. Do NOT suggest any other libraries.

Each idea should:
- Include exact library names, methods, parameters
- Provide step-by-step implementation guide
- Target improving metrics from evaluator analysis
- Be implementable correctly with minimal custom logic
- Include exact code structure, function calls, constraints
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
- `what_to_optimize`: What metrics/areas to focus on (from evaluator analysis)
- `cautions`: Important implementation details to watch out for
- `approach_type`: **CRITICAL:** Must be exact "[LIBRARY].[FUNCTION]" format (e.g., "scipy.optimize.minimize", "scipy.signal.medfilt", "numpy.argsort"). **DO NOT use "Other"** - use exact library function name. This is used for tracking.

Complete ALL analysis steps (Steps 0-6), review proven techniques above, follow guidance, ensure diversity, and generate ideas that match the problem structure. Return ONLY the JSON array, no other text."""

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
        default="gpt-4o-mini",
        help="Model name (default: gpt-4o-mini)"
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
    
    # Get API key
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: API key required. Set --api-key or OPENAI_API_KEY env var")
        sys.exit(1)
    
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

