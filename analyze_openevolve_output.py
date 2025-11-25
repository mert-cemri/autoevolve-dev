#!/usr/bin/env python3
"""
Analyze and plot score vs iterations from openevolve_output_multi_child_v2 checkpoints.

QUICK START:
  python analyze_openevolve_output_multi_child_v2.py [directory]              # Plot evolution
  python analyze_openevolve_output_multi_child_v2.py [directory] --analyze   # Full LLM analysis (needs OPENAI_API_KEY)

Features:
- Plot score evolution with parent-child comparisons (green=improved, red=regressed)
- Comprehensive LLM-powered analysis of evolution trajectory and mutations
- Intelligent mutation selection for faster analysis
- Actionable insights and recommendations

Usage:
    python analyze_openevolve_output_multi_child_v2.py [directory] [--stats] [--analyze] [-o plot.png]
"""

import json
import re
import argparse
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# Optional dependencies
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# Constants
SCORE_FIELDS = ["speedup_score", "overall_score", "composite_score", "combined_score", "score", 
                "correctness_score", "performance_score"]
SIGNIFICANT_CHANGE_THRESHOLD = 0.01
MAJOR_CHANGE_THRESHOLD_PCT = 0.03
MAX_CODE_LENGTH = 8000
MAX_MUTATIONS_TO_ANALYZE = 12
TOP_IMPROVEMENTS_COUNT = 5
TOP_REGRESSIONS_COUNT = 5
DIVERSE_SAMPLES_COUNT = 3


def find_checkpoints(output_dir: Path):
    """Find all checkpoint directories."""
    checkpoints_dir = output_dir / "checkpoints"
    if not checkpoints_dir.exists():
        return []
    
    checkpoints = []
    for cp_dir in checkpoints_dir.iterdir():
        if not cp_dir.is_dir():
            continue
        match = re.search(r"checkpoint_(\d+)", cp_dir.name)
        if match:
            checkpoints.append((int(match.group(1)), cp_dir))
    
    return sorted(checkpoints, key=lambda x: x[0])


def get_score(metrics: Dict) -> Optional[float]:
    """Extract score from metrics dict, trying multiple field names."""
    for field in SCORE_FIELDS:
        if field in metrics:
            score = metrics[field]
            if score is not None:
                return float(score)
    return None


def get_metric_name(metrics: Dict) -> Optional[str]:
    """Get the name of the metric field used."""
    for field in SCORE_FIELDS:
        if field in metrics:
            score = metrics[field]
            if score is not None:
                return field
    return None


def detect_prompt_type(data: Dict) -> Optional[str]:
    """Detect if program was generated with exploitation or exploration prompt."""
    try:
        prompts = data.get("prompts")
        # Handle None, empty dict, or non-dict cases
        if prompts is None:
            return None
        if not isinstance(prompts, dict):
            return None
        if len(prompts) == 0:
            return None  # Empty prompts dict means no prompt info available
        
        # Check both diff_user and full_rewrite_user prompts
        user_prompt = ""
        
        # Try diff_user first
        diff_user = prompts.get("diff_user")
        if diff_user and isinstance(diff_user, dict):
            user_prompt = diff_user.get("user", "")
        
        # If not found, try full_rewrite_user
        if not user_prompt:
            full_rewrite_user = prompts.get("full_rewrite_user")
            if full_rewrite_user and isinstance(full_rewrite_user, dict):
                user_prompt = full_rewrite_user.get("user", "")
        
        if not isinstance(user_prompt, str) or not user_prompt:
            return None
        
        if "selected from the archive of top-performing programs (elite selection)" in user_prompt:
            return "exploitation"
        elif "selected through diversity-driven sampling to explore different" in user_prompt:
            return "exploration"
    except (KeyError, AttributeError, TypeError):
        pass
    return None


def load_all_programs(checkpoints, verbose=False):
    """Load all programs from all checkpoints."""
    all_programs = []
    program_scores = {}
    program_codes = {}
    program_prompt_types = {}  # program_id -> prompt_type
    program_template_types = {}  # program_id -> template_type (diff_user/full_rewrite_user/none)
    program_file_paths = {}  # program_id -> relative file path
    
    total_checkpoints = len(checkpoints)
    for idx, (cp_iter, cp_dir) in enumerate(checkpoints):
        if verbose:
            print(f"  Loading checkpoint {cp_iter} ({idx+1}/{total_checkpoints})...", end="\r")
        
        programs_dir = cp_dir / "programs"
        if not programs_dir.exists():
            continue
        
        programs_loaded = 0
        for prog_file in programs_dir.glob("*.json"):
            try:
                with open(prog_file) as f:
                    data = json.load(f)
                iteration = data.get("iteration_found")
                metrics = data.get("metrics", {})
                score = get_score(metrics)
                program_id = data.get("id")
                parent_id = data.get("parent_id")
                code = data.get("code")
                
                # Detect prompt type (exploitation/exploration)
                prompt_type = detect_prompt_type(data)
                
                # Detect template type (diff_user/full_rewrite_user)
                template_type = "none"
                prompts = data.get("prompts") or {}
                if isinstance(prompts, dict):
                    if "diff_user" in prompts:
                        template_type = "diff_user"
                    elif "full_rewrite_user" in prompts:
                        template_type = "full_rewrite_user"
                
                # Store file path (relative to output_dir)
                if program_id:
                    program_template_types[program_id] = template_type
                    # Store relative path from checkpoint directory
                    rel_path = f"checkpoints/checkpoint_{cp_iter}/programs/{prog_file.name}"
                    program_file_paths[program_id] = rel_path
                
                if iteration is not None and score is not None and program_id:
                    all_programs.append((iteration, score, program_id, parent_id))
                    program_scores[program_id] = score
                    if code:
                        program_codes[program_id] = code
                    # Always store prompt_type, even if None (so we can distinguish None from missing)
                    program_prompt_types[program_id] = prompt_type
                    programs_loaded += 1
            except (json.JSONDecodeError, IOError, KeyError, ValueError):
                continue
        
        if verbose:
            print(f"  Checkpoint {cp_iter}: loaded {programs_loaded} programs" + " " * 20)
    
    if verbose:
        print(f"\n  Total: {len(all_programs)} programs loaded")
    
    return all_programs, program_scores, program_codes, program_prompt_types, program_template_types, program_file_paths


def load_task_config(output_dir: Path, verbose=False) -> Dict:
    """Load config.yaml from task directory (parent of openevolve_output_multi_child_v2)."""
    if not HAS_YAML:
        if verbose:
            print("  ⚠ yaml package not installed, cannot load config")
        return {}
    
    # Find config.yaml in parent directory
    task_dir = output_dir.parent
    config_files = [
        task_dir / "config.yaml",
        task_dir / "config.yml",
    ]
    
    # Also try one level up
    parent_dir = task_dir.parent
    config_files.extend([
        parent_dir / "config.yaml",
        parent_dir / "config.yml",
    ])
    
    # Try to find any config_*.yaml files
    if task_dir.exists():
        for config_file in task_dir.glob("config*.yaml"):
            if config_file not in config_files:
                config_files.append(config_file)
    
    # Try each config file
    for config_file in config_files:
        if config_file.exists():
            try:
                if verbose:
                    print(f"  Loading config from: {config_file}")
                with open(config_file) as f:
                    config = yaml.safe_load(f)
                if config:
                    return config
            except Exception as e:
                if verbose:
                    print(f"  ⚠ Error loading {config_file}: {e}")
                continue
    
    if verbose:
        print(f"  ⚠ No config.yaml found (checked: {output_dir.parent})")
    return {}


def analyze_directory(output_dir: Path, verbose=False):
    """Extract data from checkpoints."""
    if verbose:
        print("Finding checkpoints...")
    checkpoints = find_checkpoints(output_dir)
    if not checkpoints:
        return {}, [], {}, {}, [], {}, {}
    
    if verbose:
        print(f"Found {len(checkpoints)} checkpoints")
        print("Loading checkpoint data...")
    
    best_scores = {}
    for cp_iter, cp_dir in checkpoints:
        best_info = cp_dir / "best_program_info.json"
        if best_info.exists():
            try:
                with open(best_info) as f:
                    data = json.load(f)
                score = get_score(data.get("metrics", {}))
                if score is not None:
                    best_scores[cp_iter] = score
            except (json.JSONDecodeError, IOError, KeyError):
                pass
    
    if verbose:
        print("Loading all programs...")
    all_programs, program_scores, program_codes, program_prompt_types, program_template_types, program_file_paths = load_all_programs(checkpoints, verbose=verbose)
    
    if verbose:
        print("Loading task configuration...")
    task_config = load_task_config(output_dir, verbose=verbose)
    
    return best_scores, all_programs, program_scores, program_codes, checkpoints, task_config, program_prompt_types, program_template_types, program_file_paths


def call_llm(client, prompt: str, task_context: str = "", model: str = "gpt-5", max_tokens: int = 4000) -> str:
    """Call OpenAI API."""
    system_message = """You are an expert evolutionary algorithm debugger. Your goal is to identify WHY evolution failed or succeeded, 
point to SPECIFIC parent code/logic that caused problems, and provide ACTIONABLE fixes for the evolution process itself.

Focus on:
1. Evolution process issues (not just code bugs)
2. Specific parent code/logic that led to harmful mutations
3. Actionable recommendations to fix evolution strategy
4. Deep retrospective insights that help improve future runs

Be EXTREMELY crisp, useful, and grounded. Every insight must be actionable."""
    
    if task_context:
        system_message += f"\n\nTASK CONTEXT:\n{task_context}"
    
    try:
        # Try gpt-5 first, fallback to gpt-4o
        models_to_try = ["gpt-5", "gpt-4o"] if model == "gpt-5" else [model]
        for model_name in models_to_try:
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2,  # Lower temperature for more focused analysis
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content
            except Exception as e:
                if model_name == models_to_try[-1]:  # Last model failed
                    raise e
                continue  # Try next model
    except Exception as e:
        return f"Error calling LLM: {e}"


def analyze_mutation(client, parent_code: str, child_code: str, parent_score: float, 
                    child_score: float, iteration: int, task_context: str = "") -> Dict:
    """Analyze a single mutation with LLM - deep retrospective analysis."""
    score_change = child_score - parent_score
    status = "improved" if score_change > 0 else "regressed"
    change_pct = abs(score_change / parent_score * 100) if parent_score != 0 else 0
    
    # Truncate code for analysis (keep within token limits)
    parent_trunc = parent_code[:MAX_CODE_LENGTH]
    child_trunc = child_code[:MAX_CODE_LENGTH]
    
    prompt = f"""You are debugging WHY this mutation {status} and identifying SPECIFIC parent code/logic issues that need fixing.

PARENT PROGRAM (score: {parent_score:.6f}) - ANALYZE THIS FOR PROBLEMS:
```python
{parent_trunc}
```

CHILD PROGRAM (score: {child_score:.6f}, iteration: {iteration}):
```python
{child_trunc}
```

MUTATION RESULT:
- Score change: {score_change:+.6f} ({change_pct:.2f}% {'increase' if score_change > 0 else 'decrease'})
- Status: {status.upper()}

CRITICAL TASK: Identify SPECIFIC parent code/logic flaws and evolution process issues.

REQUIRED OUTPUT (JSON format):
{{
  "mutation_type": "one of: algorithm_change, optimization, refactoring, error_handling, logic_fix, parameter_tuning, code_structure, other",
  "key_changes": [
    "Specific change 1 with exact code references (e.g., 'Line 45: Changed X to Y')",
    "Specific change 2 with exact code references",
    "Specific change 3 with exact code references"
  ],
  "parent_logic_analysis": "What was the parent's core logic/approach? What SPECIFIC algorithmic decisions/flaws in parent code? Point to exact problematic patterns.",
  "child_logic_analysis": "What is the child's core logic/approach? How does it differ fundamentally?",
  "parent_code_problems": "If regressed: What SPECIFIC parent code/logic flaws led to this bad mutation? Reference exact lines, functions, algorithms. What in the parent made it vulnerable to harmful mutations?",
  "what_helped": "If improved: What SPECIFIC code/logic changes led to improvement? Reference exact lines, functions, algorithms. Why did this work?",
  "what_harmed": "If regressed: What SPECIFIC code/logic changes caused regression? Reference exact lines, functions, algorithms. Why did this fail?",
  "what_didnt_happen": "What improvements COULD have been made but weren't? What did the child miss that might have helped?",
  "evolution_issue": "What evolution process issue does this reveal? (e.g., 'mutation strategy too aggressive', 'parent selection biased toward flawed code', 'missing diversity')",
  "root_cause": "Deep analysis: What is the ROOT CAUSE of why this mutation {status}? What underlying principle or pattern explains the result?",
  "explanation": "2-3 sentences synthesizing the analysis. Reference specific code sections, algorithms, or logic patterns.",
  "quality": <number 1-10>,
  "actionable": "One specific, actionable recommendation to fix the evolution process based on this mutation"
}}

CRITICAL REQUIREMENTS:
- If REGRESSED: Focus on identifying SPECIFIC parent code/logic flaws that made it vulnerable
- Reference SPECIFIC line numbers, function names, and code sections
- Identify evolution process issues (mutation strategy, selection, diversity)
- Point out what COULD have been done but wasn't
- Provide ROOT CAUSE analysis, not surface-level observations
- Be technical and precise - this is evolution debugging
- Return ONLY valid JSON"""
    
    response = call_llm(client, prompt, task_context=task_context, max_tokens=2000)
    
    # Try to parse JSON from response
    try:
        # Extract JSON if wrapped in markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))
        # Try without code blocks
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except (json.JSONDecodeError, ValueError, KeyError):
        pass
    
    # Fallback: return structured text if JSON parsing failed
    return {
        "mutation_type": "unknown",
        "key_changes": ["Unable to parse changes"],
        "parent_logic_analysis": "",
        "child_logic_analysis": "",
        "parent_code_problems": "",
        "what_helped": "",
        "what_harmed": "",
        "what_didnt_happen": "",
        "evolution_issue": "",
        "root_cause": "",
        "explanation": response[:500] if len(response) > 0 else "Analysis failed",
        "quality": 5,
        "actionable": "Review mutation pattern manually"
    }


def analyze_evolution_trajectory(client, best_scores: Dict, all_programs: List, 
                                program_scores: Dict, task_context: str = "") -> str:
    """Analyze overall evolution trajectory - deep retrospective."""
    sorted_best = sorted(best_scores.items())
    iterations = [it for it, _ in sorted_best]
    scores = [s for _, s in sorted_best]
    
    # Count improvements/regressions
    improved_count = sum(1 for _, score, _, parent_id in all_programs 
                        if parent_id and parent_id in program_scores 
                        and score > program_scores[parent_id])
    regressed_count = sum(1 for _, score, _, parent_id in all_programs 
                         if parent_id and parent_id in program_scores 
                         and score < program_scores[parent_id])
    
    # Calculate improvement rate
    improvement_rate = improved_count / (improved_count + regressed_count) * 100 if (improved_count + regressed_count) > 0 else 0
    
    # Find stagnation periods
    stagnant_periods = []
    if len(scores) > 1:
        for i in range(1, len(scores)):
            if scores[i] <= scores[i-1]:
                stagnant_periods.append((iterations[i-1], iterations[i]))
    
    # Build progression text
    progression_lines = [f"  Iteration {it}: {s:.6f}" for it, s in sorted_best]
    progression_text = "\n".join(progression_lines)
    
    # Build stagnation text
    if stagnant_periods:
        stagnation_lines = [f"  Iterations {start}-{end}" for start, end in stagnant_periods[:5]]
        stagnation_text = "\n".join(stagnation_lines)
    else:
        stagnation_text = "  None detected"
    
    improvement_pct = ((max(scores) - scores[0]) / scores[0] * 100) if scores[0] != 0 else 0
    
    prompt = f"""You are debugging WHY evolution succeeded/failed. Focus on evolution process issues and actionable fixes.

EVOLUTION METRICS:
- Iteration range: {min(iterations)} to {max(iterations)} ({len(iterations)} checkpoints)
- Initial score: {scores[0]:.6f}
- Final score: {scores[-1]:.6f}
- Best score achieved: {max(scores):.6f}
- Total improvement: {max(scores) - scores[0]:.6f} ({improvement_pct:.1f}%)
- Mutations that improved: {improved_count}
- Mutations that regressed: {regressed_count}
- Improvement rate: {improvement_rate:.1f}%

SCORE PROGRESSION (all checkpoints):
{progression_text}

STAGNATION PERIODS (no improvement):
{stagnation_text}

TASK: Identify evolution process issues and provide actionable fixes.

OUTPUT FORMAT:
1. EVOLUTION PHASES (what happened, 2-3 phases):
   - Identify distinct phases with specific iteration ranges
   - For EACH phase: What mutation strategy was used? What code patterns emerged?
   - What evolution process issue caused each phase? (exploration exhaustion, convergence, diversity loss)

2. BREAKTHROUGH MOMENTS (what worked, specific iterations):
   - When did major improvements occur?
   - For EACH breakthrough: What SPECIFIC change succeeded? Why?
   - What can we learn about successful mutation patterns?
   - What should be REPLICATED?

3. STALLING POINTS (what failed, specific iterations):
   - When and WHY did evolution stall?
   - What SPECIFIC evolution process issue caused stagnation?
   - What parent code/logic patterns characterized stagnation?
   - What SHOULD have happened but didn't?
   - What is the ACTIONABLE fix?

4. EVOLUTION PROCESS ASSESSMENT (actionable insights):
   - Did the evolution strategy work? Why or why not?
   - What SPECIFIC evolution process problems caused failures?
   - What SPECIFIC parent code/logic patterns caused problems?
   - What is the ACTIONABLE fix for the evolution strategy?

Be EXTREMELY specific and actionable. Focus on evolution process issues and fixes, not just code analysis."""
    
    return call_llm(client, prompt, task_context=task_context, max_tokens=4000)


def identify_critical_moments(client, all_programs: List, program_scores: Dict, 
                            program_codes: Dict, best_scores: Dict, task_context: str = "") -> str:
    """Identify critical breakthrough and failure moments - deep retrospective."""
    # Find major improvements
    major_improvements = []
    major_regressions = []
    
    for iteration, score, prog_id, parent_id in all_programs:
        if parent_id and parent_id in program_scores:
            parent_score = program_scores[parent_id]
            score_change = score - parent_score
            score_change_pct = abs(score_change / parent_score) if parent_score != 0 else 0
            
            if score_change > 0 and score_change_pct > MAJOR_CHANGE_THRESHOLD_PCT:
                major_improvements.append((iteration, prog_id, parent_id, score_change, score_change_pct))
            elif score_change < 0 and score_change_pct > MAJOR_CHANGE_THRESHOLD_PCT:
                major_regressions.append((iteration, prog_id, parent_id, score_change, score_change_pct))
    
    # Sort and take top examples
    major_improvements.sort(key=lambda x: x[3], reverse=True)
    major_regressions.sort(key=lambda x: x[3])  # Most negative first
    
    improvements_text = []
    improvement_codes = []
    for it, child_id, parent_id, change, pct in major_improvements[:10]:
        if child_id in program_codes and parent_id in program_codes:
            improvements_text.append(f"  Iteration {it}: +{change:.6f} (+{pct*100:.1f}%)")
            # Include code snippets for analysis
            parent_code_snip = program_codes[parent_id][:2000] if len(program_codes[parent_id]) > 2000 else program_codes[parent_id]
            child_code_snip = program_codes[child_id][:2000] if len(program_codes[child_id]) > 2000 else program_codes[child_id]
            improvement_codes.append(f"\n  Iteration {it}:\n    Parent code (score {program_scores[parent_id]:.6f}):\n```python\n{parent_code_snip}\n```\n    Child code (score {program_scores[child_id]:.6f}):\n```python\n{child_code_snip}\n```")
    
    regressions_text = []
    regression_codes = []
    for it, child_id, parent_id, change, pct in major_regressions[:10]:
        if child_id in program_codes and parent_id in program_codes:
            regressions_text.append(f"  Iteration {it}: {change:.6f} ({pct*100:.1f}% worse)")
            # Include code snippets for analysis - focus on parent problems
            parent_code_snip = program_codes[parent_id][:2000] if len(program_codes[parent_id]) > 2000 else program_codes[parent_id]
            child_code_snip = program_codes[child_id][:2000] if len(program_codes[child_id]) > 2000 else program_codes[child_id]
            regression_codes.append(f"\n  Iteration {it}:\n    Parent code (score {program_scores[parent_id]:.6f}) - ANALYZE FOR PROBLEMS:\n```python\n{parent_code_snip}\n```\n    Child code (score {program_scores[child_id]:.6f}):\n```python\n{child_code_snip}\n```")
    
    # Build text blocks
    breakthroughs_text = "\n".join(improvements_text) if improvements_text else '  None found'
    failures_text = "\n".join(regressions_text) if regressions_text else '  None found'
    breakthroughs_code_text = "\n".join(improvement_codes) if improvement_codes else ""
    failures_code_text = "\n".join(regression_codes) if regression_codes else ""
    
    best_progression_lines = [f"  Iteration {it}: {s:.6f}" for it, s in sorted(best_scores.items())]
    best_progression_text = "\n".join(best_progression_lines)
    
    prompt = f"""You are debugging WHY evolution succeeded/failed at critical moments. Focus on identifying SPECIFIC parent code/logic problems and evolution process issues.

MAJOR BREAKTHROUGHS (>3% improvement):
{breakthroughs_text}

BREAKTHROUGH CODE ANALYSIS:
{breakthroughs_code_text}

MAJOR FAILURES (>3% regression):
{failures_text}

FAILURE CODE ANALYSIS (focus on parent problems):
{failures_code_text}

BEST SCORE PROGRESSION (checkpoints):
{best_progression_text}

TASK: Debug evolution failures and identify actionable fixes.

OUTPUT FORMAT:
1. TOP BREAKTHROUGHS (what worked, 3-5):
   For EACH breakthrough:
   - Iteration X: What SPECIFIC parent code/logic enabled this success?
   - What SPECIFIC change led to success? (reference exact code)
   - WHY did THIS work? What fundamental principle?
   - What can we learn about successful mutation patterns?
   
2. FAILURE ANALYSIS (deep diagnosis, 3-5):
   For EACH failure cluster:
   - Iterations X-Y: What SPECIFIC parent code/logic flaws caused these failures?
   - Point to EXACT problematic parent code patterns (lines, functions, algorithms)
   - WHY did these mutations fail? What was the root cause in the parent?
   - What evolution process issue does this reveal? (selection bias, mutation strategy, diversity loss)
   - What SHOULD have been done differently? (specific fixes)
   
3. EVOLUTION PROCESS ISSUES (critical insights):
   - What SPECIFIC evolution process problems caused failures?
   - What parent code patterns consistently led to harmful mutations?
   - What did the evolution MISS? What approaches should have been tried?
   - What is the ACTIONABLE fix for the evolution strategy?
   - Specific recommendations to prevent similar failures

Be EXTREMELY specific: reference exact iterations, parent code problems, evolution process flaws, and provide actionable fixes."""
    
    return call_llm(client, prompt, task_context=task_context, max_tokens=5000)


def analyze_mutation_patterns(client, mutations: List[Dict], task_context: str = "") -> str:
    """Analyze patterns across all mutations - deep retrospective."""
    if not mutations:
        return "No mutations analyzed."
    
    # Group by type
    by_type = defaultdict(list)
    for mut in mutations:
        mut_type = mut.get("mutation_type", "unknown")
        by_type[mut_type].append(mut)
    
    # Calculate success rates
    type_stats = {}
    for mut_type, muts in by_type.items():
        high_quality = sum(1 for m in muts if m.get("quality", 5) >= 7)
        total = len(muts)
        avg_quality = sum(m.get("quality", 5) for m in muts) / total if total > 0 else 0
        # Count improved vs regressed
        improved = sum(1 for m in muts if m.get("score_change", 0) > 0)
        regressed = sum(1 for m in muts if m.get("score_change", 0) < 0)
        
        type_stats[mut_type] = {
            "count": total,
            "success_rate": high_quality / total if total > 0 else 0,
            "avg_quality": avg_quality,
            "improved": improved,
            "regressed": regressed
        }
    
    # Get detailed examples with code insights
    samples_by_type = {}
    for mut_type, muts in by_type.items():
        samples_by_type[mut_type] = muts[:5]  # More examples for deeper analysis
    
    # Build statistics text
    stats_lines = []
    for t, s in sorted(type_stats.items(), key=lambda x: x[1]['count'], reverse=True):
        stats_lines.append(f"{t}: {s['count']} mutations, {s['improved']} improved / {s['regressed']} regressed, avg quality {s['avg_quality']:.1f}/10")
    stats_text = "\n".join(stats_lines)
    
    # Build detailed examples text with code insights
    examples_lines = []
    for m_type, muts in samples_by_type.items():
        examples_lines.append("="*60)
        examples_lines.append(f"{m_type.upper()} ({len(by_type[m_type])} total):")
        for m in muts[:5]:
            lines = [f"  Iteration {m.get('iteration', '?')}:"]
            if m.get('parent_logic_analysis'):
                lines.append(f"    Parent logic: {m['parent_logic_analysis'][:150]}...")
            if m.get('child_logic_analysis'):
                lines.append(f"    Child logic: {m['child_logic_analysis'][:150]}...")
            if m.get('what_helped'):
                lines.append(f"    What helped: {m['what_helped'][:150]}...")
            if m.get('what_harmed'):
                lines.append(f"    What harmed: {m['what_harmed'][:150]}...")
            if m.get('root_cause'):
                lines.append(f"    Root cause: {m['root_cause'][:150]}...")
            examples_lines.append("\n".join(lines))
    examples_text = "\n".join(examples_lines)
    
    prompt = f"""You are debugging evolution mutation patterns to identify WHAT TO FIX in the evolution process.

MUTATION TYPE STATISTICS:
{stats_text}

DETAILED EXAMPLES WITH CODE INSIGHTS BY TYPE:
{examples_text}

TASK: Identify evolution process issues and provide actionable fixes.

OUTPUT FORMAT:
1. SUCCESSFUL PATTERNS (what to keep, 3-5):
   For EACH successful type:
   - What SPECIFIC parent code/logic patterns enabled success?
   - WHY do these patterns work? What fundamental principle?
   - What can we learn from parent_logic vs child_logic?
   - Reference specific code examples
   - What makes them effective?

2. FAILING PATTERNS (what to fix, 3-5):
   For EACH failing type:
   - What SPECIFIC parent code/logic flaws caused failures?
   - Point to EXACT problematic parent patterns (reference "what_harmed" and "parent_code_problems")
   - WHY do these patterns fail? What is the root cause?
   - What evolution process issue does this reveal? (mutation strategy, selection, diversity)
   - What SHOULD have been done instead? (specific fixes)

3. EVOLUTION PROCESS FIXES (actionable recommendations):
   - What SPECIFIC evolution process problems need fixing?
   - What parent code patterns should trigger different mutation strategies?
   - What did the evolution MISS? What approaches weren't tried?
   - What can we learn from "what_didnt_happen" and "evolution_issue" analyses?
   - SPECIFIC actionable fixes for the evolution strategy
   - What is the ACTIONABLE lesson for mutation design?

Be EXTREMELY specific: reference mutation types, parent code problems, evolution process flaws, and provide actionable fixes."""
    
    return call_llm(client, prompt, task_context=task_context, max_tokens=6000)


def _extract_task_context(task_config: Dict) -> str:
    """Extract task context from config.yaml for LLM analysis."""
    task_context = ""
    prompt_config = task_config.get("prompt", {})
    system_message = prompt_config.get("system_message", "")
    
    if isinstance(system_message, str) and system_message.strip():
        task_context = f"TASK SYSTEM PROMPT:\n{system_message.strip()}\n"
    elif isinstance(system_message, list):
        task_context = f"TASK SYSTEM PROMPT:\n" + "\n".join(system_message) + "\n"
    
    # Add evolution settings
    task_info = []
    if "max_iterations" in task_config:
        task_info.append(f"Max iterations: {task_config['max_iterations']}")
    if "checkpoint_interval" in task_config:
        task_info.append(f"Checkpoint interval: {task_config['checkpoint_interval']}")
    db_config = task_config.get("database", {})
    if "population_size" in db_config:
        task_info.append(f"Population size: {db_config['population_size']}")
    if "num_islands" in db_config:
        task_info.append(f"Number of islands: {db_config['num_islands']}")
    
    if task_info:
        task_context += "\nEVOLUTION SETTINGS:\n" + "\n".join(f"- {info}" for info in task_info)
    
    return task_context


def _write_crisp_takeaways(f, mutations: List[Dict]):
    """Write crisp takeaways section to file."""
    f.write("\n\n" + "="*80 + "\n")
    f.write("CRISP TAKEAWAYS & ACTIONABLE INSIGHTS\n")
    f.write("="*80 + "\n\n")
    
    # Top successes
    top_improvements = sorted([m for m in mutations if m.get('score_change', 0) > 0], 
                            key=lambda x: x.get('score_change', 0), reverse=True)[:3]
    if top_improvements:
        f.write("🏆 TOP SUCCESSES (Study These):\n")
        f.write("-"*80 + "\n")
        for mut in top_improvements:
            it = mut.get('iteration', '?')
            change = mut.get('score_change', 0)
            f.write(f"\n  Iteration {it} (+{change:.6f}):\n")
            if mut.get('key_changes'):
                f.write(f"    Key change: {mut['key_changes'][0]}\n")
            if mut.get('what_helped'):
                help_text = mut['what_helped'][:150] + "..." if len(mut['what_helped']) > 150 else mut['what_helped']
                f.write(f"    Why it worked: {help_text}\n")
            f.write(f"    → File: checkpoints/checkpoint_{it}/programs/*.json\n")
        f.write("\n")
    
    # Worst failures
    top_regressions = sorted([m for m in mutations if m.get('score_change', 0) < 0], 
                           key=lambda x: x.get('score_change', 0))[:3]
    if top_regressions:
        f.write("⚠️  WORST FAILURES (Avoid These Patterns):\n")
        f.write("-"*80 + "\n")
        for mut in top_regressions:
            it = mut.get('iteration', '?')
            change = mut.get('score_change', 0)
            f.write(f"\n  Iteration {it} ({change:.6f}):\n")
            if mut.get('parent_code_problems'):
                prob_text = mut['parent_code_problems'][:150] + "..." if len(mut['parent_code_problems']) > 150 else mut['parent_code_problems']
                f.write(f"    Parent problem: {prob_text}\n")
            elif mut.get('what_harmed'):
                harm_text = mut['what_harmed'][:150] + "..." if len(mut['what_harmed']) > 150 else mut['what_harmed']
                f.write(f"    What harmed: {harm_text}\n")
            if mut.get('evolution_issue'):
                f.write(f"    Evolution issue: {mut['evolution_issue']}\n")
            f.write(f"    → File: checkpoints/checkpoint_{it}/programs/*.json\n")
        f.write("\n")
    
    # Key patterns
    f.write("🔑 KEY PATTERNS:\n")
    f.write("-"*80 + "\n")
    
    successful_types = {}
    failing_types = {}
    for mut in mutations:
        mut_type = mut.get('mutation_type', 'unknown')
        if mut.get('score_change', 0) > 0:
            if mut_type not in successful_types:
                successful_types[mut_type] = []
            successful_types[mut_type].append(mut.get('iteration'))
        elif mut.get('score_change', 0) < 0:
            if mut_type not in failing_types:
                failing_types[mut_type] = []
            failing_types[mut_type].append(mut.get('iteration'))
    
    if successful_types:
        f.write("\n  ✅ DO MORE:\n")
        for mut_type, iters in list(successful_types.items())[:3]:
            f.write(f"    - {mut_type}: Works well (see iterations {', '.join(map(str, iters[:3]))})\n")
    
    if failing_types:
        f.write("\n  ❌ AVOID:\n")
        for mut_type, iters in list(failing_types.items())[:3]:
            f.write(f"    - {mut_type}: Fails (see iterations {', '.join(map(str, iters[:3]))})\n")
    
    # Evolution fixes
    evolution_issues = [m.get('evolution_issue', '') for m in mutations if m.get('evolution_issue')]
    if evolution_issues:
        f.write("\n  🔧 EVOLUTION PROCESS FIXES:\n")
        unique_issues = list(dict.fromkeys(evolution_issues))[:5]
        for issue in unique_issues:
            if issue:
                f.write(f"    - {issue}\n")
    
    # Most actionable recommendations
    f.write("\n\n💡 MOST ACTIONABLE RECOMMENDATIONS:\n")
    f.write("-"*80 + "\n")
    actionables = [m.get('actionable', '') for m in mutations if m.get('actionable') and m.get('actionable') != 'N/A']
    unique_actionables = list(dict.fromkeys(actionables))[:7]
    for i, actionable in enumerate(unique_actionables, 1):
        if actionable:
            f.write(f"  {i}. {actionable}\n")
    
    # Quick reference
    f.write("\n" + "="*80 + "\n")
    f.write("QUICK REFERENCE: Key Files to Examine\n")
    f.write("="*80 + "\n")
    if top_improvements:
        f.write("\n  Best mutations to study:\n")
        for mut in top_improvements[:3]:
            it = mut.get('iteration', '?')
            f.write(f"    - Iteration {it}: checkpoints/checkpoint_{it}/best_program.py\n")
    if top_regressions:
        f.write("\n  Failed mutations to debug:\n")
        for mut in top_regressions[:3]:
            it = mut.get('iteration', '?')
            f.write(f"    - Iteration {it}: checkpoints/checkpoint_{it}/programs/*.json\n")
    f.write("\n")


def generate_comprehensive_analysis(output_dir: Path, best_scores: Dict, all_programs: List,
                                    program_scores: Dict, program_codes: Dict, checkpoints: List, task_config: Dict):
    """Generate comprehensive LLM-powered analysis."""
    if not HAS_OPENAI:
        print("Skipping LLM analysis: openai package not installed")
        print("Install with: pip install openai")
        return
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Skipping LLM analysis: OPENAI_API_KEY not set")
        print("Set it with: export OPENAI_API_KEY=your_key")
        return
    
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE EVOLUTION ANALYSIS")
    print("="*80)
    print("This may take a few minutes...\n")
    
    # Extract task context from config
    task_context = _extract_task_context(task_config) if task_config else ""
    
    if task_context:
        print(f"✓ Task context loaded from config.yaml ({len(task_context)} chars)")
    elif task_config:
        print("⚠ Config.yaml found but no system_message in prompt section")
    else:
        print("⚠ No config.yaml found in task directory")
    
    try:
        client = OpenAI(api_key=api_key)
    except Exception as e:
        print(f"Error initializing OpenAI client: {e}")
        return
    
    # 1. Analyze trajectory
    print("\n[1/5] Analyzing evolution trajectory...")
    try:
        trajectory_analysis = analyze_evolution_trajectory(client, best_scores, all_programs, program_scores, task_context)
        print("  ✓ Trajectory analysis complete")
    except Exception as e:
        print(f"  ✗ Error: {e}")
        trajectory_analysis = "Analysis failed"
    
    # 2. Identify critical moments
    print("\n[2/5] Identifying critical moments...")
    try:
        critical_moments = identify_critical_moments(client, all_programs, program_scores, 
                                                     program_codes, best_scores, task_context)
        print("  ✓ Critical moments identified")
    except Exception as e:
        print(f"  ✗ Error: {e}")
        critical_moments = "Analysis failed"
    
    # 3. Analyze mutations (sample significant ones)
    print("\n[3/5] Analyzing mutations...")
    mutations = []
    
    # Get parent-child pairs with significant changes
    print("  Finding significant mutations...")
    improved_pairs = []
    regressed_pairs = []
    
    for iteration, score, prog_id, parent_id in all_programs:
        if parent_id and parent_id in program_scores:
            parent_score = program_scores[parent_id]
            score_change = score - parent_score
            abs_change = abs(score_change)
            if abs_change > SIGNIFICANT_CHANGE_THRESHOLD:
                if prog_id in program_codes and parent_id in program_codes:
                    pair = (iteration, prog_id, parent_id, parent_score, score, abs_change, score_change)
                    if score_change > 0:
                        improved_pairs.append(pair)
                    else:
                        regressed_pairs.append(pair)
    
    # Sort improvements by magnitude (biggest gains first)
    improved_pairs.sort(key=lambda x: x[5], reverse=True)
    # Sort regressions by magnitude (biggest losses first)
    regressed_pairs.sort(key=lambda x: x[5], reverse=True)
    
    print(f"  Found {len(improved_pairs)} improvements, {len(regressed_pairs)} regressions")
    
    # Intelligently select mutations: top improvements, worst regressions, diverse samples
    selected_pairs = []
    
    # Add top improvements
    selected_pairs.extend(improved_pairs[:TOP_IMPROVEMENTS_COUNT])
    
    # Add worst regressions (most informative for debugging)
    selected_pairs.extend(regressed_pairs[:TOP_REGRESSIONS_COUNT])
    
    # Add diverse samples from different iteration ranges
    total_available = len(improved_pairs) + len(regressed_pairs)
    if total_available > TOP_IMPROVEMENTS_COUNT + TOP_REGRESSIONS_COUNT:
        all_pairs = improved_pairs + regressed_pairs
        all_pairs.sort(key=lambda x: x[0])  # Sort by iteration
        
        if len(all_pairs) >= DIVERSE_SAMPLES_COUNT:
            step = max(1, len(all_pairs) // DIVERSE_SAMPLES_COUNT)
            diverse_indices = [i * step for i in range(DIVERSE_SAMPLES_COUNT)]
            diverse_samples = [all_pairs[i] for i in diverse_indices if i < len(all_pairs)]
            
            # Only add if not already selected
            for sample in diverse_samples:
                if sample not in selected_pairs:
                    selected_pairs.append(sample)
                    if len(selected_pairs) >= MAX_MUTATIONS_TO_ANALYZE:
                        break
    
    # Remove duplicates and sort by iteration
    selected_pairs = list(dict.fromkeys(selected_pairs))
    selected_pairs.sort(key=lambda x: x[0])
    
    print(f"  Intelligently selected {len(selected_pairs)} mutations for analysis:")
    print(f"    - Top {min(TOP_IMPROVEMENTS_COUNT, len(improved_pairs))} improvements")
    print(f"    - Top {min(TOP_REGRESSIONS_COUNT, len(regressed_pairs))} regressions")
    diverse_count = len(selected_pairs) - min(TOP_IMPROVEMENTS_COUNT, len(improved_pairs)) - min(TOP_REGRESSIONS_COUNT, len(regressed_pairs))
    if diverse_count > 0:
        print(f"    - {diverse_count} diverse samples")
    
    analyzed_count = 0
    for idx, (iteration, child_id, parent_id, parent_score, child_score, _, score_change) in enumerate(selected_pairs):
        if child_id in program_codes and parent_id in program_codes:
            status = "improved" if score_change > 0 else "regressed"
            print(f"    [{idx+1}/{len(selected_pairs)}] Iteration {iteration} ({status})...", end="\r")
            try:
                mut_analysis = analyze_mutation(client, program_codes[parent_id], 
                                               program_codes[child_id], parent_score, 
                                               child_score, iteration, task_context)
                mut_analysis["iteration"] = iteration
                mut_analysis["score_change"] = score_change
                mutations.append(mut_analysis)
                analyzed_count += 1
            except Exception as e:
                print(f"\n    ✗ Error analyzing iteration {iteration}: {e}")
    
    print(f"\n  ✓ Analyzed {analyzed_count} mutations")
    
    # 4. Analyze patterns
    print("\n[4/5] Analyzing mutation patterns...")
    try:
        pattern_analysis = analyze_mutation_patterns(client, mutations, task_context)
        print("  ✓ Pattern analysis complete")
    except Exception as e:
        print(f"  ✗ Error: {e}")
        pattern_analysis = "Analysis failed"
    
    # 5. Generate final summary
    print("\n[5/5] Generating final summary...")
    summary_prompt = f"""Create an EXTREMELY USEFUL executive summary focused on evolution debugging and actionable fixes.

TRAJECTORY ANALYSIS:
{trajectory_analysis}

CRITICAL MOMENTS:
{critical_moments}

MUTATION PATTERNS:
{pattern_analysis}

TASK: Synthesize into a CRISP, ACTIONABLE summary that helps fix evolution issues.

OUTPUT FORMAT:
1. EXECUTIVE SUMMARY (crisp, 3-4 sentences):
   - Did evolution work? Why or why not?
   - What SPECIFIC evolution process issue caused failures?
   - What SPECIFIC parent code/logic patterns caused problems?
   - What is the MAIN ACTIONABLE INSIGHT?

2. WHAT WORKED (specific and actionable, 3-5 bullet points):
   - What SPECIFIC parent code/logic patterns enabled success?
   - What SPECIFIC mutations succeeded? (reference iterations)
   - WHY did they work? (root cause)
   - What should be REPLICATED in future runs?

3. WHAT FAILED (specific parent code problems, 4-6 bullet points):
   - What SPECIFIC parent code/logic flaws caused harmful mutations?
   - Point to EXACT problematic patterns (reference "parent_code_problems" and "what_harmed")
   - What SPECIFIC evolution process issues led to failures?
   - WHY did they fail? (root cause)
   - What SHOULD have been done differently?

4. EVOLUTION PROCESS ISSUES (critical fixes, 3-5 bullet points):
   - What SPECIFIC evolution process problems need fixing?
   - What did "evolution_issue" analyses reveal?
   - What did the evolution MISS? (reference "what_didnt_happen")
   - What mutation/selection strategies failed?
   - What diversity/maintenance issues occurred?

5. ACTIONABLE FIXES (specific recommendations, 5-7 items):
   - SPECIFIC fixes for the evolution process
   - What parent code patterns should trigger different strategies?
   - What mutation types should be emphasized/avoided?
   - What selection/diversity mechanisms need fixing?
   - SPECIFIC next steps to improve evolution

Be EXTREMELY crisp, useful, and actionable. Every point must help fix evolution. Reference specific parent code problems, evolution process issues, and provide concrete fixes."""
    
    try:
        final_summary = call_llm(client, summary_prompt, task_context=task_context, max_tokens=4000)
        print("  ✓ Summary generated")
    except Exception as e:
        print(f"  ✗ Error: {e}")
        final_summary = "Summary generation failed"
    
    # Output comprehensive report
    print("\n" + "="*80)
    print("COMPREHENSIVE EVOLUTION ANALYSIS REPORT")
    print("="*80)
    
    print("\n" + "="*80)
    print("EXECUTIVE SUMMARY")
    print("="*80)
    print(final_summary)
    
    print("\n" + "="*80)
    print("DETAILED ANALYSIS")
    print("="*80)
    
    print("\n" + "-"*80)
    print("EVOLUTION TRAJECTORY")
    print("-"*80)
    print(trajectory_analysis)
    
    print("\n" + "-"*80)
    print("CRITICAL MOMENTS")
    print("-"*80)
    print(critical_moments)
    
    print("\n" + "-"*80)
    print("MUTATION PATTERNS")
    print("-"*80)
    print(pattern_analysis)
    
    print("\n" + "-"*80)
    print(f"ANALYZED MUTATIONS (Intelligently Selected - Deep Analysis)")
    print("-"*80)
    for mut in mutations:
        print(f"\n[Iteration {mut['iteration']}] {mut.get('mutation_type', 'unknown').upper()}")
        print(f"  Score change: {mut['score_change']:+.6f}")
        print(f"  Quality rating: {mut['quality']}/10")
        if mut.get('parent_logic_analysis'):
            print(f"  Parent logic: {mut['parent_logic_analysis'][:200]}...")
        if mut.get('child_logic_analysis'):
            print(f"  Child logic: {mut['child_logic_analysis'][:200]}...")
        if mut.get('what_helped'):
            print(f"  ✓ What helped: {mut['what_helped'][:200]}...")
        if mut.get('parent_code_problems'):
            print(f"  ⚠ Parent code problems: {mut['parent_code_problems'][:200]}...")
        if mut.get('what_harmed'):
            print(f"  ✗ What harmed: {mut['what_harmed'][:200]}...")
        if mut.get('what_didnt_happen'):
            print(f"  ⚠ What didn't happen: {mut['what_didnt_happen'][:200]}...")
        if mut.get('evolution_issue'):
            print(f"  🔧 Evolution issue: {mut['evolution_issue'][:200]}...")
        if mut.get('root_cause'):
            print(f"  🔍 Root cause: {mut['root_cause'][:200]}...")
        if mut.get('key_changes'):
            print(f"  Key changes: {', '.join(mut['key_changes'][:3])}")
        print(f"  Explanation: {mut.get('explanation', '')[:300]}...")
        print(f"  → Actionable: {mut.get('actionable', 'N/A')}")
    
    # Print crisp takeaways
    print("\n" + "="*80)
    print("CRISP TAKEAWAYS & ACTIONABLE INSIGHTS")
    print("="*80)
    
    top_improvements = sorted([m for m in mutations if m.get('score_change', 0) > 0], 
                              key=lambda x: x.get('score_change', 0), reverse=True)[:3]
    if top_improvements:
        print("\n🏆 TOP SUCCESSES (Study These):")
        print("-"*80)
        for mut in top_improvements:
            it = mut.get('iteration', '?')
            change = mut.get('score_change', 0)
            print(f"\n  Iteration {it} (+{change:.6f}):")
            if mut.get('key_changes'):
                print(f"    Key change: {mut['key_changes'][0]}")
            if mut.get('what_helped'):
                help_text = mut['what_helped'][:120] + "..." if len(mut['what_helped']) > 120 else mut['what_helped']
                print(f"    Why it worked: {help_text}")
            print(f"    → File: checkpoints/checkpoint_{it}/programs/*.json")
    
    top_regressions = sorted([m for m in mutations if m.get('score_change', 0) < 0], 
                            key=lambda x: x.get('score_change', 0))[:3]
    if top_regressions:
        print("\n⚠️  WORST FAILURES (Avoid These Patterns):")
        print("-"*80)
        for mut in top_regressions:
            it = mut.get('iteration', '?')
            change = mut.get('score_change', 0)
            print(f"\n  Iteration {it} ({change:.6f}):")
            if mut.get('parent_code_problems'):
                prob_text = mut['parent_code_problems'][:120] + "..." if len(mut['parent_code_problems']) > 120 else mut['parent_code_problems']
                print(f"    Parent problem: {prob_text}")
            elif mut.get('what_harmed'):
                harm_text = mut['what_harmed'][:120] + "..." if len(mut['what_harmed']) > 120 else mut['what_harmed']
                print(f"    What harmed: {harm_text}")
            if mut.get('evolution_issue'):
                print(f"    Evolution issue: {mut['evolution_issue']}")
            print(f"    → File: checkpoints/checkpoint_{it}/programs/*.json")
    
    print("\n💡 TOP ACTIONABLE FIXES:")
    print("-"*80)
    actionables = [m.get('actionable', '') for m in mutations if m.get('actionable') and m.get('actionable') != 'N/A']
    unique_actionables = list(dict.fromkeys(actionables))[:5]
    for i, actionable in enumerate(unique_actionables, 1):
        if actionable:
            print(f"  {i}. {actionable}")
    
    print("\n" + "="*80)
    
    # Save to file
    report_file = output_dir / "evolution_analysis_report.txt"
    print(f"\nSaving full report to: {report_file}")
    try:
        with open(report_file, "w") as f:
            f.write("="*80 + "\n")
            f.write("COMPREHENSIVE EVOLUTION ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write("EXECUTIVE SUMMARY\n")
            f.write("="*80 + "\n")
            f.write(final_summary + "\n\n")
            f.write("="*80 + "\n")
            f.write("DETAILED ANALYSIS\n")
            f.write("="*80 + "\n\n")
            f.write("--- EVOLUTION TRAJECTORY ---\n")
            f.write(trajectory_analysis + "\n\n")
            f.write("--- CRITICAL MOMENTS ---\n")
            f.write(critical_moments + "\n\n")
            f.write("--- MUTATION PATTERNS ---\n")
            f.write(pattern_analysis + "\n\n")
            f.write("--- ALL ANALYZED MUTATIONS (Deep Retrospective) ---\n")
            for mut in mutations:
                f.write(f"\n[Iteration {mut['iteration']}] {mut.get('mutation_type', 'unknown')}\n")
                f.write(f"Score change: {mut['score_change']:+.6f}\n")
                f.write(f"Quality: {mut['quality']}/10\n")
                if mut.get('parent_logic_analysis'):
                    f.write(f"\nPARENT LOGIC ANALYSIS:\n{mut['parent_logic_analysis']}\n")
                if mut.get('child_logic_analysis'):
                    f.write(f"\nCHILD LOGIC ANALYSIS:\n{mut['child_logic_analysis']}\n")
                if mut.get('key_changes'):
                    f.write(f"\nKEY CHANGES:\n")
                    for change in mut['key_changes']:
                        f.write(f"  - {change}\n")
                if mut.get('what_helped'):
                    f.write(f"\nWHAT HELPED:\n{mut['what_helped']}\n")
                if mut.get('parent_code_problems'):
                    f.write(f"\nPARENT CODE PROBLEMS:\n{mut['parent_code_problems']}\n")
                if mut.get('what_harmed'):
                    f.write(f"\nWHAT HARMED:\n{mut['what_harmed']}\n")
                if mut.get('what_didnt_happen'):
                    f.write(f"\nWHAT DIDN'T HAPPEN:\n{mut['what_didnt_happen']}\n")
                if mut.get('evolution_issue'):
                    f.write(f"\nEVOLUTION PROCESS ISSUE:\n{mut['evolution_issue']}\n")
                if mut.get('root_cause'):
                    f.write(f"\nROOT CAUSE:\n{mut['root_cause']}\n")
                f.write(f"\nEXPLANATION:\n{mut.get('explanation', '')}\n")
                f.write(f"\nACTIONABLE:\n{mut.get('actionable', 'N/A')}\n")
                f.write("-"*80 + "\n")
            
            # Add crisp takeaways section
            _write_crisp_takeaways(f, mutations)
        
        print("  ✓ Report saved successfully")
    except Exception as e:
        print(f"  ✗ Error saving report: {e}")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


def plot_data(best_scores, all_programs, program_scores, output_path=None, output_dir=None, program_prompt_types=None, verbose=False):
    """Plot scatter with best score line and colored points.
    
    Uses different markers for exploitation vs exploration:
    - Squares (□) for exploration-generated programs
    - Triangles (△) for exploitation-generated programs
    - Colors: green for improved, red for regressed
    """
    if not all_programs:
        print("No program data to plot")
        return
    
    if program_prompt_types is None:
        program_prompt_types = {}
    
    # Detect metric name
    metric_name = None
    if output_dir:
        best_info = None
        # Try to get metric name from best_program_info.json
        best_info_path = Path(output_dir) / "best" / "best_program_info.json"
        if best_info_path.exists():
            best_info = best_info_path
        else:
            # Try checkpoints
            checkpoints_dir = Path(output_dir) / "checkpoints"
            if checkpoints_dir.exists():
                for cp_dir in sorted(checkpoints_dir.iterdir()):
                    if cp_dir.is_dir():
                        candidate = cp_dir / "best_program_info.json"
                        if candidate.exists():
                            best_info = candidate
                            break
        
        if best_info:
            try:
                with open(best_info) as f:
                    data = json.load(f)
                metric_name = get_metric_name(data.get("metrics", {}))
            except (json.JSONDecodeError, IOError, KeyError):
                pass
    
    # If still not found, try from program data
    if not metric_name and all_programs:
        # Check first program file if available
        # We'd need to load it, but for now just use a default
        metric_name = "score"  # Default fallback
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # First, build unique_prog_data with corrected iterations (needed for plotting)
    # This must happen BEFORE classification so we use corrected iterations
    unique_prog_data_temp = {}
    program_file_paths = {}  # prog_id -> relative file path
    
    # First pass: collect all programs and their file paths
    if output_dir:
        checkpoints_dir = Path(output_dir) / "checkpoints"
        if checkpoints_dir.exists():
            for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                if not cp_dir.is_dir():
                    continue
                programs_dir = cp_dir / "programs"
                if not programs_dir.exists():
                    continue
                for prog_file in programs_dir.glob("*.json"):
                    try:
                        with open(prog_file) as f:
                            data = json.load(f)
                        prog_id = data.get("id")
                        if prog_id:
                            # Store relative path from openevolve_output_multi_child_v2
                            rel_path = prog_file.relative_to(Path(output_dir))
                            program_file_paths[prog_id] = str(rel_path)
                    except:
                        pass
    
    # Build unique_prog_data with corrected iterations
    for iteration, score, prog_id, parent_id in all_programs:
        if prog_id:
            # Fix: If program has iteration=0 but also has a parent_id, find actual iteration
            # This is for MIGRANT programs only - seed programs (no parent_id) stay at iteration 0
            actual_iteration = iteration
            if iteration == 0 and parent_id and output_dir:
                # This is a migrant program - find actual iteration from earliest checkpoint
                checkpoints_dir = Path(output_dir) / "checkpoints"
                earliest_checkpoint = None
                if checkpoints_dir.exists():
                    for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                        if not cp_dir.is_dir():
                            continue
                        match = re.search(r'checkpoint_(\d+)', cp_dir.name)
                        if not match:
                            continue
                        cp_num = int(match.group(1))
                        
                        programs_dir = cp_dir / "programs"
                        if not programs_dir.exists():
                            continue
                        
                        prog_file = programs_dir / f"{prog_id}.json"
                        if prog_file.exists():
                            if earliest_checkpoint is None or cp_num < earliest_checkpoint:
                                earliest_checkpoint = cp_num
                
                # Use earliest checkpoint number as actual iteration for migrants
                if earliest_checkpoint is not None:
                    actual_iteration = earliest_checkpoint
            
            # Skip migrant programs that we couldn't find actual iteration for
            if actual_iteration == 0 and parent_id:
                continue
            
            if prog_id not in unique_prog_data_temp:
                file_path = program_file_paths.get(prog_id, "unknown")
                unique_prog_data_temp[prog_id] = (actual_iteration, score, parent_id, file_path)
            else:
                prev_iter, prev_score, prev_parent, prev_path = unique_prog_data_temp[prog_id]
                if actual_iteration is not None and actual_iteration != 0:
                    if prev_iter is None or prev_iter == 0 or actual_iteration < prev_iter:
                        file_path = program_file_paths.get(prog_id, prev_path)
                        unique_prog_data_temp[prog_id] = (actual_iteration, score, parent_id, file_path)
                elif actual_iteration == 0 and prev_iter is None:
                    file_path = program_file_paths.get(prog_id, prev_path)
                    unique_prog_data_temp[prog_id] = (actual_iteration, score, parent_id, file_path)
    
    # Classify programs: improved vs regressed, separated by prompt type
    # Use unique_prog_data_temp which has corrected iterations
    improved_exploitation = []
    improved_exploration = []
    improved_neither = []
    regressed_exploitation = []
    regressed_exploration = []
    regressed_neither = []
    
    # Track which programs are parents of other programs (so we can plot them)
    parent_programs = set()
    for prog_id, (iteration, score, parent_id, file_path) in unique_prog_data_temp.items():
        if parent_id:
            parent_programs.add(parent_id)
    
    # Collect migrant program information
    migrant_info = {}  # prog_id -> (island, parent_id, source_island if available)
    if output_dir:
        checkpoints_dir = Path(output_dir) / "checkpoints"
        if checkpoints_dir.exists():
            for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                if not cp_dir.is_dir():
                    continue
                programs_dir = cp_dir / "programs"
                if not programs_dir.exists():
                    continue
                for prog_file in programs_dir.glob("*.json"):
                    try:
                        with open(prog_file) as f:
                            data = json.load(f)
                        prog_id = data.get("id")
                        metadata = data.get("metadata", {})
                        if metadata.get("migrant") and prog_id:
                            if prog_id not in migrant_info:
                                # Get parent's island to determine source island
                                parent_id = data.get("parent_id")
                                source_island = None
                                if parent_id and output_dir:
                                    # Find parent's island
                                    for cp_dir2 in sorted(checkpoints_dir.glob("checkpoint_*")):
                                        programs_dir2 = cp_dir2 / "programs"
                                        if not programs_dir2.exists():
                                            continue
                                        for prog_file2 in programs_dir2.glob("*.json"):
                                            try:
                                                with open(prog_file2) as f2:
                                                    p_data = json.load(f2)
                                                    if p_data.get("id") == parent_id:
                                                        p_metadata = p_data.get("metadata", {})
                                                        source_island = p_metadata.get("island")
                                                        break
                                            except:
                                                pass
                                        if source_island is not None:
                                            break
                                
                                migrant_info[prog_id] = {
                                    "island": metadata.get("island"),
                                    "parent_id": parent_id,
                                    "source_island": source_island
                                }
                    except:
                        pass
    
    for prog_id, (iteration, score, parent_id, file_path) in unique_prog_data_temp.items():
        prompt_type = program_prompt_types.get(prog_id)
        # Convert None to "unknown" for consistency
        if prompt_type is None:
            prompt_type = "unknown"
        
        if parent_id and parent_id in program_scores:
            parent_score = program_scores[parent_id]
            if score > parent_score:
                # Improved
                if prompt_type == "exploitation":
                    improved_exploitation.append((iteration, score))
                elif prompt_type == "exploration":
                    improved_exploration.append((iteration, score))
                else:
                    improved_neither.append((iteration, score))
            elif score < parent_score:
                # Regressed
                if prompt_type == "exploitation":
                    regressed_exploitation.append((iteration, score))
                elif prompt_type == "exploration":
                    regressed_exploration.append((iteration, score))
                else:
                    regressed_neither.append((iteration, score))
            else:
                # Equal score - still plot it so arrows can start from it
                if prompt_type == "exploitation":
                    improved_neither.append((iteration, score))
                elif prompt_type == "exploration":
                    improved_neither.append((iteration, score))
                else:
                    improved_neither.append((iteration, score))
        # Plot programs that are parents of other programs (so arrows can start from them)
        # Even if we can't compare them to their own parent
        elif prog_id in parent_programs:
            # This program is a parent - plot it so arrows can start from it
            if prompt_type == "exploitation":
                improved_neither.append((iteration, score))
            elif prompt_type == "exploration":
                improved_neither.append((iteration, score))
            else:
                improved_neither.append((iteration, score))
        # Also plot seed programs (no parent)
        elif not parent_id:
            # Seed programs - plot them as "neither" (no parent to compare)
            if prompt_type == "exploitation":
                improved_neither.append((iteration, score))
            elif prompt_type == "exploration":
                improved_neither.append((iteration, score))
            else:
                improved_neither.append((iteration, score))
    
    # Build best till now line using UNIQUE programs only (by program ID)
    # Use the unique_prog_data_temp we already built above
    unique_prog_data = unique_prog_data_temp
    
    # Build best_at_iteration from unique programs only, tracking which program achieved it
    best_at_iteration = {}
    best_program_at_iteration = {}  # iteration -> (prog_id, file_path)
    best_program_parent_at_iteration = {}  # iteration -> parent_id (for arrows)
    for prog_id, (iteration, score, parent_id, file_path) in unique_prog_data.items():
        if iteration is not None:
            if iteration not in best_at_iteration or score > best_at_iteration[iteration]:
                best_at_iteration[iteration] = score
                best_program_at_iteration[iteration] = (prog_id, file_path)
                best_program_parent_at_iteration[iteration] = parent_id
    
    best_till_now_iterations = []
    best_till_now_scores = []
    best_breakthrough_iterations = []  # Only iterations where score improved
    best_breakthrough_scores = []
    cumulative_best = None
    
    for iteration in sorted(best_at_iteration.keys()):
        score = best_at_iteration[iteration]
        if cumulative_best is None or score > cumulative_best:
            cumulative_best = score
            # Only mark iterations where score actually improved
            best_breakthrough_iterations.append(iteration)
            best_breakthrough_scores.append(cumulative_best)
        best_till_now_iterations.append(iteration)
        best_till_now_scores.append(cumulative_best)
    
    # Debug: Print what we're tracking
    if verbose:
        print(f"\nDEBUG: Found {len(best_at_iteration)} iterations with best scores")
        print(f"DEBUG: Found {len(best_breakthrough_iterations)} breakthrough iterations")
        print(f"DEBUG: Breakthrough iterations: {sorted(best_breakthrough_iterations)}")
    
    # Print best scores to terminal
    if best_breakthrough_iterations:
        metric_display = f" ({metric_name})" if metric_name else ""
        print("\n" + "="*60)
        print(f"BEST SCORES{metric_display} (Breakthrough Iterations)")
        print("="*60)
        print(f"Total breakthrough iterations: {len(best_breakthrough_iterations)}")
        print("Yellow markers are plotted at these iterations:")
        print("(Markers: △=Exploitation, □=Exploration, ○=Unknown)")
        for it, score in zip(best_breakthrough_iterations, best_breakthrough_scores):
            if it in best_program_at_iteration:
                prog_id, file_path = best_program_at_iteration[it]
                parent_id = best_program_parent_at_iteration.get(it)
                # Get prompt type for this program
                prompt_type = program_prompt_types.get(prog_id, "unknown")
                if prompt_type == "exploitation":
                    marker = "△"
                    category = "EXPLOITATION"
                elif prompt_type == "exploration":
                    marker = "□"
                    category = "EXPLORATION"
                else:
                    marker = "○"
                    category = "UNKNOWN"
                
                # Find parent info for display
                parent_info = ""
                if parent_id and parent_id in unique_prog_data:
                    parent_iter, parent_score, _, _ = unique_prog_data[parent_id]
                    parent_info = f" (parent: iter {parent_iter}, score {parent_score:.6f})"
                
                print(f"  Iteration {it:4d}: {score:.6f} ← YELLOW MARKER ({marker} {category}){parent_info}")
                print(f"    Program: {prog_id}")
                print(f"    File: {file_path}")
            else:
                print(f"  Iteration {it:4d}: {score:.6f} ← YELLOW MARKER")
        print("="*60 + "\n")
    
    # Plot best score line
    if best_till_now_iterations:
        ax.plot(best_till_now_iterations, best_till_now_scores, 'k--', 
               linewidth=2, label='Best till now', alpha=0.7)
        # Add hollow yellow markers only on iterations where best score improved
        # Use different markers based on prompt type: triangle for exploitation, square for exploration, circle for unknown
        if best_breakthrough_iterations:
            # Debug: verify we're plotting the right number
            if verbose:
                print(f"DEBUG: Plotting {len(best_breakthrough_iterations)} yellow markers at iterations: {best_breakthrough_iterations}")
            
            # Separate by prompt type for different markers and collect parent info for arrows
            breakthrough_exploitation = []
            breakthrough_exploration = []
            breakthrough_unknown = []
            breakthrough_parent_info = []  # (child_iter, child_score, parent_iter, parent_score, prompt_type)
            
            for it, score in zip(best_breakthrough_iterations, best_breakthrough_scores):
                if it in best_program_at_iteration:
                    prog_id, _ = best_program_at_iteration[it]
                    parent_id = best_program_parent_at_iteration.get(it)
                    prompt_type = program_prompt_types.get(prog_id, "unknown")
                    
                    # Find parent iteration and score for arrow
                    parent_iter = None
                    parent_score = None
                    parent_found_where = None
                    is_migrant = False  # Track if parent is a migrant program
                    if parent_id:
                        # First try unique_prog_data (most accurate)
                        if parent_id in unique_prog_data:
                            parent_iter, parent_score, parent_parent_id, _ = unique_prog_data[parent_id]
                            parent_found_where = "unique_prog_data"
                            
                            # If parent has iteration=0, try to find actual iteration from earliest checkpoint
                            # BUT ONLY if this is a migrant program (has a parent_id)
                            if parent_iter == 0 and parent_parent_id is not None and output_dir:
                                # This is a migrant program - find actual iteration
                                checkpoints_dir = Path(output_dir) / "checkpoints"
                                earliest_checkpoint = None
                                # Find earliest checkpoint where parent appears
                                for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                                    if not cp_dir.is_dir():
                                        continue
                                    match = re.search(r'checkpoint_(\d+)', cp_dir.name)
                                    if not match:
                                        continue
                                    cp_num = int(match.group(1))
                                    
                                    programs_dir = cp_dir / "programs"
                                    if not programs_dir.exists():
                                        continue
                                    
                                    prog_file = programs_dir / f"{parent_id}.json"
                                    if prog_file.exists():
                                        if earliest_checkpoint is None or cp_num < earliest_checkpoint:
                                            earliest_checkpoint = cp_num
                                            # Load metadata to check if migrant
                                            try:
                                                with open(prog_file) as f:
                                                    data = json.load(f)
                                                    metadata = data.get("metadata", {})
                                                    is_migrant = metadata.get("migrant", False)
                                            except:
                                                pass
                                
                                # Use earliest checkpoint number as actual iteration
                                if earliest_checkpoint is not None:
                                    parent_iter = earliest_checkpoint
                                    parent_found_where = "checkpoint_based"
                                
                                # If still 0, try finding from parent's parent iteration
                                if parent_iter == 0 and output_dir:
                                    checkpoints_dir = Path(output_dir) / "checkpoints"
                                    for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                                        if not cp_dir.is_dir():
                                            continue
                                        programs_dir = cp_dir / "programs"
                                        if not programs_dir.exists():
                                            continue
                                        for prog_file in programs_dir.glob("*.json"):
                                            try:
                                                with open(prog_file) as f:
                                                    data = json.load(f)
                                                    if data.get("id") == parent_id and data.get("parent_id"):
                                                        p_parent_id = data.get("parent_id")
                                                        # Find parent's parent iteration
                                                        if p_parent_id in unique_prog_data:
                                                            p_parent_iter, _, _, _ = unique_prog_data[p_parent_id]
                                                            if p_parent_iter is not None and p_parent_iter > 0:
                                                                # Parent was created after its parent, use parent's iteration as estimate
                                                                parent_iter = p_parent_iter
                                                                parent_found_where = "parent_based_estimate"
                                                                break
                                            except:
                                                pass
                                        if parent_iter != 0:
                                            break
                        # Fallback: try to find parent in all_programs (even if filtered out)
                        elif parent_id in program_scores:
                            parent_score = program_scores[parent_id]
                            # Find parent iteration from all_programs - use FIRST occurrence
                            for p_iter, p_score, p_id, _ in all_programs:
                                if p_id == parent_id:
                                    # Use the first valid iteration we find (even if 0)
                                    if p_iter is not None:
                                        parent_iter = p_iter
                                        parent_found_where = "all_programs"
                                        
                                        # If iteration is 0, try to find actual iteration from earliest checkpoint
                                        # BUT ONLY if this is a migrant program (has a parent_id)
                                        if parent_iter == 0 and output_dir:
                                            # First check if parent is a migrant by loading its data
                                            parent_is_migrant = False
                                            checkpoints_dir = Path(output_dir) / "checkpoints"
                                            for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                                                if not cp_dir.is_dir():
                                                    continue
                                                programs_dir = cp_dir / "programs"
                                                if not programs_dir.exists():
                                                    continue
                                                prog_file = programs_dir / f"{parent_id}.json"
                                                if prog_file.exists():
                                                    try:
                                                        with open(prog_file) as f:
                                                            data = json.load(f)
                                                            # Only correct iteration if parent has a parent_id (is a migrant)
                                                            if data.get("parent_id") is not None:
                                                                parent_is_migrant = True
                                                                metadata = data.get("metadata", {})
                                                                is_migrant = metadata.get("migrant", False)
                                                    except:
                                                        pass
                                                    break
                                            
                                            # Only correct iteration for migrant programs
                                            if parent_is_migrant:
                                                earliest_checkpoint = None
                                                # Find earliest checkpoint where parent appears
                                                for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                                                    if not cp_dir.is_dir():
                                                        continue
                                                    match = re.search(r'checkpoint_(\d+)', cp_dir.name)
                                                    if not match:
                                                        continue
                                                    cp_num = int(match.group(1))
                                                    
                                                    programs_dir = cp_dir / "programs"
                                                    if not programs_dir.exists():
                                                        continue
                                                    
                                                    prog_file = programs_dir / f"{parent_id}.json"
                                                    if prog_file.exists():
                                                        if earliest_checkpoint is None or cp_num < earliest_checkpoint:
                                                            earliest_checkpoint = cp_num
                                                
                                                # Use earliest checkpoint number as actual iteration
                                                if earliest_checkpoint is not None:
                                                    parent_iter = earliest_checkpoint
                                                    parent_found_where = "checkpoint_based"
                                    break
                            # If still not found, try loading directly from files
                            if parent_iter is None:
                                if output_dir:
                                    checkpoints_dir = Path(output_dir) / "checkpoints"
                                    for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                                        if not cp_dir.is_dir():
                                            continue
                                        programs_dir = cp_dir / "programs"
                                        if not programs_dir.exists():
                                            continue
                                        for prog_file in programs_dir.glob("*.json"):
                                            try:
                                                with open(prog_file) as f:
                                                    data = json.load(f)
                                                    if data.get("id") == parent_id:
                                                        parent_iter = data.get("iteration_found")
                                                        if parent_score is None:
                                                            parent_score = get_score(data.get("metrics", {}))
                                                        
                                                        # Check if this is a migrant program
                                                        metadata = data.get("metadata", {})
                                                        is_migrant = metadata.get("migrant", False)
                                                        
                                                        # If iteration is 0, find actual iteration from earliest checkpoint
                                                        # BUT ONLY if this is a migrant program (has a parent_id)
                                                        if parent_iter == 0 and data.get("parent_id") is not None:
                                                            # This is a migrant program - find actual iteration
                                                            checkpoints_dir2 = Path(output_dir) / "checkpoints"
                                                            earliest_checkpoint = None
                                                            # Find earliest checkpoint where parent appears
                                                            for cp_dir2 in sorted(checkpoints_dir2.glob("checkpoint_*")):
                                                                if not cp_dir2.is_dir():
                                                                    continue
                                                                match = re.search(r'checkpoint_(\d+)', cp_dir2.name)
                                                                if not match:
                                                                    continue
                                                                cp_num = int(match.group(1))
                                                                
                                                                programs_dir2 = cp_dir2 / "programs"
                                                                if not programs_dir2.exists():
                                                                    continue
                                                                
                                                                prog_file2 = programs_dir2 / f"{parent_id}.json"
                                                                if prog_file2.exists():
                                                                    if earliest_checkpoint is None or cp_num < earliest_checkpoint:
                                                                        earliest_checkpoint = cp_num
                                                            
                                                            # Use earliest checkpoint number as actual iteration
                                                            if earliest_checkpoint is not None:
                                                                parent_iter = earliest_checkpoint
                                                                parent_found_where = "checkpoint_based"
                                                            else:
                                                                parent_found_where = "direct_file_load"
                                                        else:
                                                            parent_found_where = "direct_file_load"
                                                        break
                                            except:
                                                pass
                                        if parent_iter is not None:
                                            break
                        else:
                            parent_found_where = "not_found"
                    
                    # Debug: store parent lookup info for printing
                    if verbose and parent_id:
                        print(f"DEBUG: Child iter {it}, parent_id={parent_id[:8]}..., found_in={parent_found_where}, parent_iter={parent_iter}, parent_score={parent_score}")
                    
                    if prompt_type == "exploitation":
                        breakthrough_exploitation.append((it, score))
                        if parent_iter is not None and parent_score is not None:
                            breakthrough_parent_info.append((it, score, parent_iter, parent_score, "exploitation", is_migrant))
                    elif prompt_type == "exploration":
                        breakthrough_exploration.append((it, score))
                        if parent_iter is not None and parent_score is not None:
                            breakthrough_parent_info.append((it, score, parent_iter, parent_score, "exploration", is_migrant))
                    else:
                        breakthrough_unknown.append((it, score))
                        # Also add parent info for unknown prompts so arrows can be drawn
                        if parent_iter is not None and parent_score is not None:
                            breakthrough_parent_info.append((it, score, parent_iter, parent_score, "unknown", is_migrant))
                else:
                    breakthrough_unknown.append((it, score))
                    # Also add parent info for unknown prompts so arrows can be drawn
                    if parent_id:
                        # Try to find parent info even if not in unique_prog_data
                        if parent_id in unique_prog_data:
                            parent_iter, parent_score, _, _ = unique_prog_data[parent_id]
                            if parent_iter is not None and parent_score is not None:
                                breakthrough_parent_info.append((it, score, parent_iter, parent_score, "unknown", False))
            
            # Plot with different markers
            if breakthrough_exploitation:
                iterations, scores = zip(*breakthrough_exploitation)
                ax.scatter(iterations, scores, facecolors='none', edgecolors='yellow', 
                          linewidths=2, s=100, marker='^', label='New best (exploitation)', zorder=5)
            
            if breakthrough_exploration:
                iterations, scores = zip(*breakthrough_exploration)
                ax.scatter(iterations, scores, facecolors='none', edgecolors='yellow', 
                          linewidths=2, s=100, marker='s', label='New best (exploration)', zorder=5)
            
            if breakthrough_unknown:
                iterations, scores = zip(*breakthrough_unknown)
                ax.scatter(iterations, scores, facecolors='none', edgecolors='yellow', 
                          linewidths=2, s=100, marker='o', label='New best (unknown)', zorder=5)
            
            # Draw arrows from parent to child for ALL breakthroughs (including unknown)
            if breakthrough_parent_info:
                print("\n" + "="*60)
                print("PARENT-CHILD ARROWS (Dotted Black Lines)")
                print("="*60)
                arrows_drawn = 0
                arrows_missing = 0
                migrant_arrows = 0
                
                for arrow_info in breakthrough_parent_info:
                    if len(arrow_info) == 6:
                        child_iter, child_score, parent_iter, parent_score, prompt_type, is_migrant = arrow_info
                    else:
                        # Backward compatibility
                        child_iter, child_score, parent_iter, parent_score, prompt_type = arrow_info
                        is_migrant = False
                    
                    # Create dotted black arrow from parent to child
                    # Only draw if parent data is valid
                    if parent_iter is not None and parent_score is not None:
                        # Use different style for migrant programs: dashed blue instead of dotted black
                        if is_migrant:
                            arrow = FancyArrowPatch(
                                (parent_iter, parent_score),
                                (child_iter, child_score),
                                arrowstyle='->', 
                                mutation_scale=20,
                                color='blue',
                                alpha=0.6,
                                linewidth=2,
                                linestyle='--',  # Dashed line for migrants
                                zorder=4
                            )
                            migrant_arrows += 1
                            migrant_label = " [MIGRANT]"
                        else:
                            arrow = FancyArrowPatch(
                                (parent_iter, parent_score),
                                (child_iter, child_score),
                                arrowstyle='->', 
                                mutation_scale=20,
                                color='black',
                                alpha=0.7,
                                linewidth=1.5,
                                linestyle=':',  # Dotted line (using ':' for dotted, '--' is dashed)
                                zorder=4
                            )
                            migrant_label = ""
                        
                        ax.add_patch(arrow)
                        arrows_drawn += 1
                        if prompt_type == "exploitation":
                            marker = "△"
                        elif prompt_type == "exploration":
                            marker = "□"
                        else:
                            marker = "○"
                        print(f"  ✓ Arrow drawn: Iter {parent_iter:3d} ({parent_score:.6f}) → Iter {child_iter:3d} ({child_score:.6f}) [{marker} {prompt_type.upper()}]{migrant_label}")
                    else:
                        arrows_missing += 1
                        if prompt_type == "exploitation":
                            marker = "△"
                        elif prompt_type == "exploration":
                            marker = "□"
                        else:
                            marker = "○"
                        # Find which breakthrough this is to get parent_id for debugging
                        for it, score in zip(best_breakthrough_iterations, best_breakthrough_scores):
                            if it == child_iter and score == child_score:
                                if it in best_program_at_iteration:
                                    prog_id = best_program_at_iteration[it][0]
                                    parent_id = best_program_parent_at_iteration.get(it)
                                    print(f"  ✗ Arrow MISSING: Iter {child_iter:3d} ({child_score:.6f}) [{marker} {prompt_type.upper()}]")
                                    print(f"      Child program: {prog_id[:8]}...")
                                    print(f"      Parent ID: {parent_id[:8] if parent_id else 'None'}...")
                                    if parent_id:
                                        if parent_id in unique_prog_data:
                                            p_iter, p_score, _, _ = unique_prog_data[parent_id]
                                            print(f"      Parent found in unique_prog_data: iter {p_iter}, score {p_score:.6f}")
                                        elif parent_id in program_scores:
                                            p_score = program_scores[parent_id]
                                            # Try to find parent iteration
                                            p_iter_found = None
                                            for p_iter, _, p_id, _ in all_programs:
                                                if p_id == parent_id and p_iter is not None:
                                                    p_iter_found = p_iter
                                                    break
                                            if p_iter_found is not None:
                                                print(f"      Parent found in all_programs: iter {p_iter_found}, score {p_score:.6f}")
                                            else:
                                                print(f"      Parent score found: {p_score:.6f}, but iteration not found in all_programs")
                                                # Try direct file load
                                                p_iter_file = None
                                                if output_dir:
                                                    checkpoints_dir = Path(output_dir) / "checkpoints"
                                                    for cp_dir in sorted(checkpoints_dir.glob("checkpoint_*")):
                                                        if not cp_dir.is_dir():
                                                            continue
                                                        programs_dir = cp_dir / "programs"
                                                        if not programs_dir.exists():
                                                            continue
                                                        for prog_file in programs_dir.glob("*.json"):
                                                            try:
                                                                with open(prog_file) as f:
                                                                    data = json.load(f)
                                                                    if data.get("id") == parent_id:
                                                                        p_iter_file = data.get("iteration_found")
                                                                        print(f"      Parent found in file {prog_file.name}: iter {p_iter_file}, score {p_score:.6f}")
                                                                        if p_iter_file == 0:
                                                                            p_parent_id = data.get("parent_id")
                                                                            if p_parent_id:
                                                                                print(f"      WARNING: Parent has iteration_found=0 but also has parent_id={p_parent_id[:8]}... (incorrect labeling)")
                                                                        break
                                                            except:
                                                                pass
                                                        if p_iter_file is not None:
                                                            break
                                                if p_iter_file is None:
                                                    print(f"      Parent not found in any checkpoint files")
                                        else:
                                            print(f"      Parent ID exists but parent program not found in any data")
                                    break
                                break
                
                print(f"\n  Total arrows drawn: {arrows_drawn}")
                if migrant_arrows > 0:
                    print(f"  Migrant arrows (dashed blue): {migrant_arrows} (showing migration path)")
                if arrows_missing > 0:
                    print(f"  Missing arrows: {arrows_missing} (parent data not available)")
                print("="*60 + "\n")
    
    # Print migration statistics
    if migrant_info:
        print("\n" + "="*60)
        print("MIGRATION STATISTICS")
        print("="*60)
        print(f"Total unique migrant programs: {len(migrant_info)}")
        
        # Group by destination island
        by_island = {}
        for prog_id, info in migrant_info.items():
            island = info.get("island")
            if island is not None:
                if island not in by_island:
                    by_island[island] = []
                by_island[island].append((prog_id, info))
        
        for island in sorted(by_island.keys()):
            migrants = by_island[island]
            print(f"\nIsland {island}: {len(migrants)} migrants")
            # Show source islands
            source_counts = {}
            for prog_id, info in migrants:
                source = info.get("source_island")
                if source is not None:
                    source_counts[source] = source_counts.get(source, 0) + 1
                else:
                    source_counts["unknown"] = source_counts.get("unknown", 0) + 1
            
            for source, count in sorted(source_counts.items()):
                if source == "unknown":
                    print(f"  From unknown source: {count}")
                else:
                    print(f"  From island {source}: {count}")
        
        # Show which breakthrough programs are migrants
        breakthrough_migrants = []
        for it, score in zip(best_breakthrough_iterations, best_breakthrough_scores):
            if it in best_program_at_iteration:
                prog_id, _ = best_program_at_iteration[it]
                if prog_id in migrant_info:
                    info = migrant_info[prog_id]
                    breakthrough_migrants.append((it, score, prog_id, info))
        
        if breakthrough_migrants:
            print(f"\nBreakthrough programs that are migrants: {len(breakthrough_migrants)}")
            for it, score, prog_id, info in breakthrough_migrants:
                island = info.get("island")
                source = info.get("source_island")
                if source is not None:
                    print(f"  Iter {it}: {prog_id[:8]}... (island {source} → {island})")
                else:
                    print(f"  Iter {it}: {prog_id[:8]}... (island {island})")
        
        print("="*60 + "\n")
    
    # Find best program and all its descendants, draw sky blue arrows
    if unique_prog_data and best_breakthrough_iterations:
        # Find the best program (highest score at the end)
        best_prog_id = None
        best_prog_score = None
        best_prog_iter = None
        
        # Get the final best program
        if best_breakthrough_iterations:
            final_iter = max(best_breakthrough_iterations)
            if final_iter in best_program_at_iteration:
                best_prog_id, _ = best_program_at_iteration[final_iter]
                if best_prog_id in unique_prog_data:
                    best_prog_iter, best_prog_score, _, _ = unique_prog_data[best_prog_id]
        
        if best_prog_id:
            # Build parent->children mapping
            children_map = {}  # parent_id -> list of (child_id, child_iter, child_score)
            for prog_id, (iteration, score, parent_id, _) in unique_prog_data.items():
                if parent_id:
                    if parent_id not in children_map:
                        children_map[parent_id] = []
                    children_map[parent_id].append((prog_id, iteration, score))
            
            # Recursively find all descendants of best program
            def find_descendants(prog_id, visited=None):
                if visited is None:
                    visited = set()
                if prog_id in visited:
                    return []
                visited.add(prog_id)
                
                descendants = []
                if prog_id in children_map:
                    for child_id, child_iter, child_score in children_map[prog_id]:
                        descendants.append((child_id, child_iter, child_score))
                        # Recursively get grandchildren
                        descendants.extend(find_descendants(child_id, visited))
                return descendants
            
            all_descendants = find_descendants(best_prog_id)
            
            if all_descendants:
                print("\n" + "="*60)
                print(f"BEST PROGRAM LINEAGE (Sky Blue Arrows)")
                print("="*60)
                print(f"Best program: {best_prog_id[:8]}... (iter {best_prog_iter}, score {best_prog_score:.6f})")
                print(f"Total descendants: {len(all_descendants)}")
                
                # Draw sky blue arrows from best program to all direct children
                # Also draw arrows from children to grandchildren, etc.
                lineage_arrows_drawn = 0
                
                # Track if we've added the label to legend
                lineage_label_added = False
                
                # First, draw arrows from best program to direct children
                if best_prog_id in children_map:
                    for child_id, child_iter, child_score in children_map[best_prog_id]:
                        if child_iter is not None and child_score is not None:
                            arrow = FancyArrowPatch(
                                (best_prog_iter, best_prog_score),
                                (child_iter, child_score),
                                arrowstyle='->',
                                mutation_scale=15,
                                color='#0066CC',  # Darker blue
                                alpha=0.7,
                                linewidth=1.5,
                                linestyle='-',
                                zorder=3,
                                label='Best program lineage' if not lineage_label_added else ''
                            )
                            ax.add_patch(arrow)
                            lineage_arrows_drawn += 1
                            lineage_label_added = True
                            print(f"  ✓ Dark blue arrow: Best (iter {best_prog_iter:3d}) → Child {child_id[:8]}... (iter {child_iter:3d}, score {child_score:.6f})")
                
                # Then, draw arrows from children to grandchildren, etc.
                for child_id, child_iter, child_score in all_descendants:
                    if child_id in children_map:
                        for grandchild_id, grandchild_iter, grandchild_score in children_map[child_id]:
                            if grandchild_iter is not None and grandchild_score is not None:
                                arrow = FancyArrowPatch(
                                    (child_iter, child_score),
                                    (grandchild_iter, grandchild_score),
                                    arrowstyle='->',
                                    mutation_scale=15,
                                    color='#0066CC',  # Darker blue
                                    alpha=0.6,
                                    linewidth=1.2,
                                    linestyle='-',
                                    zorder=3
                                )
                                ax.add_patch(arrow)
                                lineage_arrows_drawn += 1
                
                # Add a manual legend entry for the lineage arrows
                from matplotlib.lines import Line2D
                lineage_legend = Line2D([0], [0], color='#0066CC', linewidth=1.5, 
                                       label=f'Best program lineage ({lineage_arrows_drawn} arrows)')
                ax.add_artist(ax.legend(handles=[lineage_legend], loc='upper left', fontsize=9, framealpha=0.8))
                
                print(f"\n  Total sky blue lineage arrows drawn: {lineage_arrows_drawn}")
                print("="*60 + "\n")
    
    # NEW: Plot full lineage for ALL programs (faint gray lines)
    # This connects every single program to its parent if the parent is on the plot
    if unique_prog_data:
        print("\n" + "="*60)
        print("PLOTTING ALL LINEAGES (Background Web)")
        print("="*60)
        all_arrows_count = 0
        for prog_id, (child_iter, child_score, parent_id, _) in unique_prog_data.items():
            if parent_id and parent_id in unique_prog_data:
                parent_iter, parent_score, _, _ = unique_prog_data[parent_id]
                
                # Skip if same exact point or invalid coords
                if (child_iter == parent_iter and child_score == parent_score) or \
                   child_iter is None or child_score is None or \
                   parent_iter is None or parent_score is None:
                    continue
                
                arrow = FancyArrowPatch(
                    (parent_iter, parent_score),
                    (child_iter, child_score),
                    arrowstyle='->',
                    mutation_scale=8,
                    color='gray',
                    alpha=0.1,  # Very faint to avoid clutter
                    linewidth=0.5,
                    zorder=1  # Behind everything
                )
                ax.add_patch(arrow)
                all_arrows_count += 1
        print(f"  Drawn {all_arrows_count} background lineage connections")
        print("="*60 + "\n")

    # Plot improved programs with different markers
    if improved_exploitation:
        iterations, scores = zip(*improved_exploitation)
        ax.scatter(iterations, scores, c='green', alpha=0.6, s=50, 
                  marker='^', label=f'Improved (exploitation) [{len(improved_exploitation)}]', 
                  edgecolors='darkgreen', linewidths=0.5)
    
    if improved_exploration:
        iterations, scores = zip(*improved_exploration)
        ax.scatter(iterations, scores, c='green', alpha=0.6, s=50, 
                  marker='s', label=f'Improved (exploration) [{len(improved_exploration)}]', 
                  edgecolors='darkgreen', linewidths=0.5)
    
    if improved_neither:
        iterations, scores = zip(*improved_neither)
        ax.scatter(iterations, scores, c='green', alpha=0.6, s=30, 
                  marker='o', label=f'Improved (unknown prompt) [{len(improved_neither)}]', 
                  edgecolors='darkgreen', linewidths=0.5)
        if verbose:
            print(f"DEBUG: Plotting {len(improved_neither)} improved 'unknown' programs as circles")
    
    # Plot regressed programs with different markers
    if regressed_exploitation:
        iterations, scores = zip(*regressed_exploitation)
        ax.scatter(iterations, scores, c='red', alpha=0.6, s=50, 
                  marker='^', label=f'Regressed (exploitation) [{len(regressed_exploitation)}]', 
                  edgecolors='darkred', linewidths=0.5)
    
    if regressed_exploration:
        iterations, scores = zip(*regressed_exploration)
        ax.scatter(iterations, scores, c='red', alpha=0.6, s=50, 
                  marker='s', label=f'Regressed (exploration) [{len(regressed_exploration)}]', 
                  edgecolors='darkred', linewidths=0.5)
    
    if regressed_neither:
        iterations, scores = zip(*regressed_neither)
        ax.scatter(iterations, scores, c='red', alpha=0.6, s=30, 
                  marker='o', label=f'Regressed (unknown prompt) [{len(regressed_neither)}]', 
                  edgecolors='darkred', linewidths=0.5)
        if verbose:
            print(f"DEBUG: Plotting {len(regressed_neither)} regressed 'unknown' programs as circles")
    
    # Plot migrant programs with special markers (star shape) and island annotations
    migrant_points = []
    if migrant_info and output_dir:
        for prog_id, (iteration, score, parent_id, file_path) in unique_prog_data_temp.items():
            if prog_id in migrant_info:
                migrant_points.append((iteration, score, prog_id, migrant_info[prog_id]))
        
        if migrant_points:
            migrant_iters, migrant_scores, migrant_prog_ids, migrant_data_list = zip(*migrant_points)
            
            # Plot migrants with star markers and different colors per island
            island_colors = {0: 'purple', 1: 'orange', 2: 'cyan', 3: 'magenta'}
            for island_num in set(m['island'] for m in migrant_data_list if m['island'] is not None):
                island_points = [(it, sc, pid, md) for it, sc, pid, md in migrant_points 
                               if md['island'] == island_num]
                if island_points:
                    iters, scs, _, _ = zip(*island_points)
                    color = island_colors.get(island_num, 'gray')
                    ax.scatter(iters, scs, c=color, alpha=0.8, s=150, 
                             marker='*', edgecolors='black', linewidths=1.5,
                             label=f'Migrants (island {island_num}) [{len(island_points)}]', zorder=6)
                    
                    # Add island number annotations
                    for it, sc, pid, md in island_points:
                        source_island = md.get('source_island')
                        if source_island is not None and source_island != island_num:
                            ax.annotate(f'{source_island}→{island_num}', 
                                      xy=(it, sc), xytext=(5, 5),
                                      textcoords='offset points', fontsize=7,
                                      color=color, fontweight='bold', alpha=0.8)
                        else:
                            ax.annotate(f'I{island_num}', 
                                      xy=(it, sc), xytext=(5, 5),
                                      textcoords='offset points', fontsize=7,
                                      color=color, fontweight='bold', alpha=0.8)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    
    # Add relative path at the top of the plot - show example folder name
    path_text = ""
    if output_dir:
        try:
            output_path = Path(output_dir).resolve()
            # Try to find the examples folder and show path from there
            parts = output_path.parts
            examples_idx = None
            for i, part in enumerate(parts):
                if part == "examples":
                    examples_idx = i
                    break
            
            if examples_idx is not None and examples_idx + 1 < len(parts):
                # Show path from examples folder onwards
                example_path = Path(*parts[examples_idx:])
                path_text = f"Path: {example_path}"
            else:
                # Try to make it relative to current working directory
                try:
                    cwd = Path.cwd().resolve()
                    rel_path = output_path.relative_to(cwd)
                    path_text = f"Path: {rel_path}"
                except ValueError:
                    # Use the last 5 path components to include example folder
                    if len(parts) > 5:
                        path_text = f"Path: .../{'/'.join(parts[-5:])}"
                    else:
                        path_text = f"Path: {output_path}"
        except Exception as e:
            # Fallback to original string
            path_text = f"Path: {output_dir}"
    
    # Set title with path
    title = 'Score vs Iterations (Green=Improved, Red=Regressed | △=Exploitation, □=Exploration)'
    if path_text:
        ax.set_title(f'{path_text}\n{title}', fontsize=14, pad=20)
    else:
        ax.set_title(title, fontsize=14)
    
    ax.grid(True, alpha=0.3)
    
    # Get existing legend handles and labels
    handles, labels = ax.get_legend_handles_labels()
    
    # Add lineage legend entry if we drew lineage arrows
    if unique_prog_data and best_breakthrough_iterations:
        final_iter = max(best_breakthrough_iterations) if best_breakthrough_iterations else None
        if final_iter and final_iter in best_program_at_iteration:
            best_prog_id, _ = best_program_at_iteration[final_iter]
            if best_prog_id:
                # Count lineage arrows
                children_map = {}
                for prog_id, (iteration, score, parent_id, _) in unique_prog_data.items():
                    if parent_id:
                        if parent_id not in children_map:
                            children_map[parent_id] = []
                        children_map[parent_id].append((prog_id, iteration, score))
                
                def count_descendants(prog_id, visited=None):
                    if visited is None:
                        visited = set()
                    if prog_id in visited:
                        return 0
                    visited.add(prog_id)
                    count = 0
                    if prog_id in children_map:
                        for child_id, _, _ in children_map[prog_id]:
                            count += 1
                            count += count_descendants(child_id, visited)
                    return count
                
                lineage_count = count_descendants(best_prog_id)
                if lineage_count > 0:
                    from matplotlib.lines import Line2D
                    lineage_handle = Line2D([0], [0], color='#0066CC', linewidth=1.5, 
                                           label=f'Best program lineage ({lineage_count} descendants)')
                    handles.append(lineage_handle)
    
    ax.legend(handles=handles, loc='best', fontsize=9)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    
    # Always show the plot
    plt.show()


def print_prompt_type_stats(all_programs, program_scores, program_prompt_types, program_template_types=None, program_file_paths=None):
    """Print statistics about exploitation vs exploration improvements/regressions."""
    if not all_programs:
        return
    
    # Track unique programs only (by program ID)
    unique_programs = {}  # prog_id -> (iteration, score, parent_id, prompt_type)
    
    for iteration, score, prog_id, parent_id in all_programs:
        if prog_id and prog_id not in unique_programs:
            prompt_type = program_prompt_types.get(prog_id)
            # Convert None to "unknown" for consistency
            if prompt_type is None:
                prompt_type = "unknown"
            unique_programs[prog_id] = (iteration, score, parent_id, prompt_type)
    
    # Count improvements and regressions by prompt type (unique programs only)
    # Also track child scores and score differences for improved/regressed cases
    stats = {
        "exploitation": {
            "improved": 0, "regressed": 0, "equal": 0, "total": 0,
            "improved_child_scores": [], "improved_diffs": [],
            "regressed_child_scores": [], "regressed_diffs": []
        },
        "exploration": {
            "improved": 0, "regressed": 0, "equal": 0, "total": 0,
            "improved_child_scores": [], "improved_diffs": [],
            "regressed_child_scores": [], "regressed_diffs": []
        },
        "unknown": {
            "improved": 0, "regressed": 0, "equal": 0, "total": 0,
            "improved_child_scores": [], "improved_diffs": [],
            "regressed_child_scores": [], "regressed_diffs": []
        }
    }
    
    for prog_id, (iteration, score, parent_id, prompt_type) in unique_programs.items():
        # Handle None prompt_type by converting to "unknown"
        if prompt_type is None:
            prompt_type = "unknown"
        
        if parent_id and parent_id in program_scores:
            parent_score = program_scores[parent_id]
            score_diff = score - parent_score
            if score > parent_score:
                stats[prompt_type]["improved"] += 1
                stats[prompt_type]["improved_child_scores"].append(score)
                stats[prompt_type]["improved_diffs"].append(score_diff)
            elif score < parent_score:
                stats[prompt_type]["regressed"] += 1
                stats[prompt_type]["regressed_child_scores"].append(score)
                stats[prompt_type]["regressed_diffs"].append(score_diff)
            else:
                stats[prompt_type]["equal"] += 1
            stats[prompt_type]["total"] += 1
    
    print("\n" + "="*80)
    print("PROMPT TYPE STATISTICS (Child vs Parent Comparison)")
    print("="*80)
    print("(Counting UNIQUE programs only - no duplicates across checkpoints)")
    
    for prompt_type in ["exploitation", "exploration", "unknown"]:
        data = stats[prompt_type]
        total = data["total"]
        if total > 0:
            improved_pct = (data["improved"] / total) * 100
            regressed_pct = (data["regressed"] / total) * 100
            equal_pct = (data["equal"] / total) * 100
            
            print(f"\n{prompt_type.upper()}:")
            print(f"  Total unique programs with parent: {total}")
            print(f"  Improved (child > parent):   {data['improved']:4d} ({improved_pct:5.1f}%)")
            print(f"  Regressed (child < parent): {data['regressed']:4d} ({regressed_pct:5.1f}%)")
            print(f"  Equal (child = parent):      {data['equal']:4d} ({equal_pct:5.1f}%)")
            
            # Score statistics for improved cases
            if data["improved_child_scores"]:
                child_scores = data["improved_child_scores"]
                diffs = data["improved_diffs"]
                avg_child = sum(child_scores) / len(child_scores)
                avg_diff = sum(diffs) / len(diffs)
                min_child = min(child_scores)
                min_diff = diffs[child_scores.index(min_child)]
                max_child = max(child_scores)
                max_diff = diffs[child_scores.index(max_child)]
                print(f"\n  IMPROVED Child Scores (difference in brackets):")
                print(f"    Average: {avg_child:.6f} ({avg_diff:+.6f})")
                print(f"    Min:     {min_child:.6f} ({min_diff:+.6f})")
                print(f"    Max:     {max_child:.6f} ({max_diff:+.6f})")
            
            # Score statistics for regressed cases
            if data["regressed_child_scores"]:
                child_scores = data["regressed_child_scores"]
                diffs = data["regressed_diffs"]
                avg_child = sum(child_scores) / len(child_scores)
                avg_diff = sum(diffs) / len(diffs)
                min_child = min(child_scores)
                min_diff = diffs[child_scores.index(min_child)]
                max_child = max(child_scores)
                max_diff = diffs[child_scores.index(max_child)]
                print(f"\n  REGRESSED Child Scores (difference in brackets):")
                print(f"    Average: {avg_child:.6f} ({avg_diff:+.6f})")
                print(f"    Min:     {min_child:.6f} ({min_diff:+.6f})")
                print(f"    Max:     {max_child:.6f} ({max_diff:+.6f})")
        else:
            print(f"\n{prompt_type.upper()}:")
            print(f"  No programs with parent found")
    
    # Also show total counts by prompt type (unique programs only)
    print("\n" + "="*80)
    print("TOTAL UNIQUE PROGRAMS BY PROMPT TYPE")
    print("="*80)
    total_by_type = {"exploitation": 0, "exploration": 0, "unknown": 0}
    for prog_id, (iteration, score, parent_id, prompt_type) in unique_programs.items():
        # Handle None prompt_type by converting to "unknown"
        if prompt_type is None:
            prompt_type = "unknown"
        total_by_type[prompt_type] += 1
    
    total_unique = len(unique_programs)
    for prompt_type in ["exploitation", "exploration", "unknown"]:
        count = total_by_type[prompt_type]
        pct = (count / total_unique) * 100 if total_unique > 0 else 0
        print(f"  {prompt_type.upper()}: {count:4d} programs ({pct:5.1f}%)")
    
    print(f"\n  TOTAL UNIQUE: {total_unique} programs")
    print(f"  (Total entries across checkpoints: {len(all_programs)})")
    print("="*80 + "\n")
    
    # Add diff_user vs full_rewrite_user stats
    if program_template_types and program_file_paths:
        template_counts = {"diff_user": 0, "full_rewrite_user": 0, "none": 0}
        template_examples = {"diff_user": None, "full_rewrite_user": None, "none": None}
        
        for prog_id in unique_programs.keys():
            template_type = program_template_types.get(prog_id, "none")
            template_counts[template_type] += 1
            # Store first example for each template type
            if template_examples[template_type] is None and prog_id in program_file_paths:
                template_examples[template_type] = program_file_paths[prog_id]
        
        print("="*80)
        print("TEMPLATE TYPE BREAKDOWN (diff_user vs full_rewrite_user)")
        print("="*80)
        for template_type in ["diff_user", "full_rewrite_user", "none"]:
            count = template_counts[template_type]
            pct = (count / total_unique) * 100 if total_unique > 0 else 0
            example_path = template_examples[template_type] or "N/A"
            print(f"  {template_type:20s}: {count:4d} programs ({pct:5.1f}%)")
            if example_path != "N/A":
                print(f"    Example: {example_path}")
        print("="*80 + "\n")


def print_stats(best_scores, all_programs, program_scores):
    """Print statistics."""
    if not best_scores:
        return
    
    sorted_best = sorted(best_scores.items())
    iterations, scores = zip(*sorted_best)
    
    # Count parent-child comparisons
    improved_count = 0
    regressed_count = 0
    for _, score, _, parent_id in all_programs:
        if parent_id and parent_id in program_scores:
            parent_score = program_scores[parent_id]
            if score > parent_score:
                improved_count += 1
            elif score < parent_score:
                regressed_count += 1
    
    print("\n" + "="*60)
    print("STATISTICS")
    print("="*60)
    print(f"Checkpoints: {len(best_scores)}")
    print(f"Total programs: {len(all_programs)}")
    print(f"Iteration range: {min(iterations)} - {max(iterations)}")
    print(f"Initial best score: {scores[0]:.6f}")
    print(f"Final best score: {scores[-1]:.6f}")
    print(f"Best score overall: {max(scores):.6f}")
    print(f"Child improved over parent: {improved_count}")
    print(f"Child regressed from parent: {regressed_count}")
    
    if len(scores) > 1:
        improvements = sum(1 for i in range(1, len(scores)) if scores[i] > scores[i-1])
        print(f"Checkpoints with improvement: {improvements}/{len(scores)-1}")
    
    stagnant = [iterations[i] for i in range(1, len(scores)) if scores[i] <= scores[i-1]]
    if stagnant:
        print(f"Stagnant checkpoints: {stagnant}")
    
    print("="*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze and plot score evolution from checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Plot score evolution
  python analyze_openevolve_output_multi_child_v2.py path/to/openevolve_output_multi_child_v2

  # Plot and show statistics
  python analyze_openevolve_output_multi_child_v2.py --stats

  # Generate comprehensive LLM analysis
  python analyze_openevolve_output_multi_child_v2.py --analyze

  # Save plot to file
  python analyze_openevolve_output_multi_child_v2.py -o evolution_plot.png
        """
    )
    parser.add_argument("root_dir", nargs="?", default=".", 
                       help="Root directory to search for openevolve_output_multi_child_v2 (default: current directory)")
    parser.add_argument("-o", "--output", help="Output file path for plot (e.g., plot.png)")
    parser.add_argument("--stats", action="store_true", 
                      help="Print detailed statistics about evolution")
    parser.add_argument("--analyze", action="store_true", 
                      help="Run comprehensive LLM-powered analysis (requires OPENAI_API_KEY)")
    parser.add_argument("--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)")
    args = parser.parse_args()
    
    if args.api_key:
        os.environ["OPENAI_API_KEY"] = args.api_key
    
    root_dir = Path(args.root_dir).resolve()
    if not root_dir.exists():
        print(f"Error: {root_dir} does not exist")
        return
    
    if "openevolve_output" in root_dir.name:
        output_dirs = [root_dir]
    # check if the root_dir is a openevolve_output_multi_child_v2 directory
    elif root_dir.name == "openevolve_output_multi_child_v2":
        output_dirs = [root_dir]
    else:
        output_dirs = sorted(root_dir.rglob("openevolve_output_multi_child_v2"))
        output_dirs = [d for d in output_dirs if d.is_dir()]
    
    if not output_dirs:
        print("No openevolve_output_multi_child_v2 directories found")
        return
    
    output_dir = output_dirs[0]
    if len(output_dirs) > 1:
        print(f"Found {len(output_dirs)} directories, using: {output_dir}")
    
    verbose = args.analyze  # Show progress when doing analysis
    best_scores, all_programs, program_scores, program_codes, checkpoints, task_config, program_prompt_types, program_template_types, program_file_paths = analyze_directory(output_dir, verbose=verbose)
    
    if not all_programs:
        print("No checkpoint data found")
        return
    
    if args.stats:
        print_stats(best_scores, all_programs, program_scores)
    
    # Always print prompt type statistics
    print_prompt_type_stats(all_programs, program_scores, program_prompt_types, program_template_types, program_file_paths)
    
    plot_data(best_scores, all_programs, program_scores, args.output, output_dir, program_prompt_types, verbose=verbose)
    
    if args.analyze:
        generate_comprehensive_analysis(output_dir, best_scores, all_programs, 
                                       program_scores, program_codes, checkpoints, task_config)


if __name__ == "__main__":
    main()
