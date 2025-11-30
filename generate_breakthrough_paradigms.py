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
    # Add previously tried ideas section if available (already formatted with approach types from process_parallel.py)
    previously_tried_section = ""
    if previously_tried_ideas and len(previously_tried_ideas) > 0:
        # previously_tried_ideas is already formatted as a list of strings with approach type grouping
        previously_tried_section = "\n".join(previously_tried_ideas) + "\n"
    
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

{previously_tried_section}**TASK: Generate breakthrough ideas to escape stagnancy**

**PARAMOUNT GOALS:**
1. **CORRECTNESS IS CRITICAL** - The suggested approach must be correct, implementable, and work properly. Incorrect implementations lead to score 0.
2. **SCORE IMPROVEMENT IS PARAMOUNT** - Achieve SIGNIFICANT score improvements. Every suggestion must substantially increase the score.

Think creatively and deeply - what simple library function could dramatically improve the score? Use your knowledge of standard libraries (numpy, scipy.*, pandas) to suggest the most effective approaches. Aim for real breakthroughs, not small tweaks.

## ⚠️ CRITICAL RULES ⚠️

**FORBIDDEN:**
- **DISCRETE problems (output is dict/list/set or discrete assignments):** ALL scipy.optimize functions are FORBIDDEN - this includes scipy.optimize.minimize (any method), scipy.optimize.linprog, scipy.optimize.differential_evolution, scipy.optimize.dual_annealing, scipy.optimize.basinhopping, and ANY other scipy.optimize function. Even with rounding/relaxation, these break constraints and fail. Use ONLY discrete heuristics (greedy, local search, linear_sum_assignment, clustering).
- **DATA PROCESSING (transform input→output):** scipy.optimize.minimize to tune parameters (multi-stage - DO NOT DO THIS)
- **ABSOLUTELY FORBIDDEN - MULTI-STAGE:** Any approach that calls one function then processes its output with another. Examples: "iirfilter then sosfiltfilt", "design filter then apply", "optimize parameters then use in function". You MUST use ONE single function call only. If you need to combine functions, it's FORBIDDEN.

**ALLOWED:**
- **DISCRETE** (dict/list/set or discrete assignments): Discrete heuristics (greedy, local search, linear_sum_assignment, clustering)
- **CONTINUOUS** (arrays of numbers):
  - **IF CONSTRAINED:** scipy.optimize.minimize is REQUIRED. Geometric structures (scipy.spatial.*) or spatial queries (scipy.spatial.cKDTree) CANNOT satisfy constraints while optimizing. Use methods that handle both equality and inequality constraints (e.g., SLSQP, trust-constr).
  - **IF UNCONSTRAINED:** scipy.optimize.minimize, geometric structures, or spatial queries are all valid.
- **DATA PROCESSING** (transform input→output): Single function calls only. For noisy data, methods robust to outliers can be more effective.

**How to use feedback above (if provided):**
- **Successful approaches:** Build on these - try variations or improvements, but don't repeat exactly
- **Failed approaches - CRITICAL:** If an `approach_type` (the exact "[LIBRARY].[FUNCTION]" identifier) appears in "Previously Tried Approaches (What Happened)" with failures, DO NOT suggest it again. The `approach_type` is the key identifier - if it failed, it's the same function and should be avoided. **DO NOT use similar function names** (e.g., `kmeans` vs `kmeans2`, `medfilt` vs `median_filter`) to bypass this rule - if a function from the same library/module failed, avoid ALL similar functions from that module. Different descriptions don't make it different - if `approach_type` matches or is similar, it's FORBIDDEN to repeat. **If a function failed with large regressions (>10%) or correctness issues, it's FORBIDDEN to suggest it again - try something completely different.**
- **Unclear results:** May be worth revisiting with better implementation, but prioritize new approaches
- **Balance:** Mix building on successes with trying genuinely new approaches

**Step 1: Identify problem type and constraints (analyze program code and evaluator code):**
1. **Problem type** (what does the program function return?):
   - Returns dict/list/set or discrete assignments → DISCRETE
   - Returns arrays of numbers (positions, parameters, coordinates, radii, function values) → CONTINUOUS
   - Transforms input arrays/DataFrames to output arrays/DataFrames → DATA PROCESSING
2. **Constraints?** (CRITICAL: Check evaluator code for validation logic):
   - Look for: validation functions (return False/True), constraint checks (inequality/equality), bounds checking, overlap/distance checks, boundary checks, feasibility requirements, any code that validates before computing metrics
   - **Rule:** If evaluator has ANY validation logic beyond metric computation, the problem has constraints
3. **CRITICAL DECISION:** If CONTINUOUS with constraints → scipy.optimize.minimize is REQUIRED (geometric structures/spatial queries will FAIL constraint validation). If CONTINUOUS without constraints → any approach is valid. If DISCRETE → discrete heuristics only. If DATA PROCESSING → single function calls only.
4. **What ONE simple library function** could solve this and achieve a breakthrough?

**Step 2: Generate 2-3 breakthrough ideas:**
- **CORRECTNESS AND SCORE IMPROVEMENT are paramount** - Every idea must be correct (implementable, works properly) AND improve the score substantially
- **ONE simple library function call only** - NO multi-stage approaches. Examples: ✅ scipy.signal.[FUNCTION] (single call), ✅ scipy.optimize.minimize (single call), ❌ "iirfilter then sosfiltfilt" (FORBIDDEN)
- **Be SPECIFIC:** "Use [LIBRARY].[FUNCTION]" with exact names and parameters
- **CRITICAL:** Follow Step 1 decision - if CONTINUOUS with constraints, scipy.optimize.minimize is REQUIRED (geometric structures/spatial queries will FAIL)
- **Match problem type** from Step 1 (discrete/continuous/data processing)
- **Check feedback above** - if an `approach_type` failed, DO NOT suggest it again
- **Use standard libraries only:** numpy, scipy.*, pandas (if DataFrames used)
- **Be creative** - suggest diverse approaches that explore different strategies
- **Balance:** Mix building on successes with trying genuinely new approaches

**Output Format (JSON array):**
- `idea`: Exact library/function name and method (e.g., "Use scipy.optimize.minimize with method='[METHOD]'", "Use scipy.signal.[FUNCTION]", "Use numpy.[FUNCTION]")
- `description`: Clear implementation guide (2-3 sentences). **CRITICAL:** Describe ONLY how to call the ONE single library function - NO multi-step processes. Include: how to call with key parameters, how it addresses evaluator metrics, ensure output format matches evaluator EXACTLY. **For scipy.optimize.minimize:** Structure variables as flat array (concatenate all decision variables), formulate constraints as function returning array (one value per constraint, >= 0 for inequalities), set bounds as list of tuples, ensure feasible initial guess, use method='SLSQP' or 'trust-constr', set options (maxiter, ftol). **DO NOT describe:** "use X then do Y", "combine X with Y" - describe ONLY the single function call.
- `what_to_optimize`: What metrics from evaluator this improves and how it achieves breakthrough. **Focus on score improvement** - explain how this will substantially increase the score.
- `cautions`: Important implementation details - output format requirements, edge cases, correctness checks. **Emphasize correctness** - what could go wrong and how to ensure the implementation is correct and improves the score.
- `approach_type`: **CRITICAL:** Must be exact "[LIBRARY].[FUNCTION]" format (e.g., "scipy.optimize.minimize", "scipy.signal.medfilt", "numpy.argsort"). **DO NOT use "Other" or generic names** - it MUST be the exact library function name. This is used for tracking - if you use "Other", feedback won't work correctly.

Return ONLY the JSON array, no other text."""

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

