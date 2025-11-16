"""
Analyze task evaluator and config to determine optimization goals.

This script reads evaluator.py and config.yaml from a task directory,
uses GPT-5 reasoning to analyze the scoring formulas, and generates a summary
of what metrics actually matter for optimization (vs just being logged).

Usage:
    python analyze_task_optimization.py <task_directory>

Output:
    Writes task_optimization_summary.json to <task_directory>/openevolve_output/logs/
"""
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def find_evaluator_file(task_dir: str) -> Optional[str]:
    """Find evaluator.py in the task directory."""
    evaluator_path = os.path.join(task_dir, "evaluator.py")
    if os.path.isfile(evaluator_path):
        return evaluator_path
    
    # Also check parent directory
    parent_evaluator = os.path.join(os.path.dirname(task_dir), "evaluator.py")
    if os.path.isfile(parent_evaluator):
        return parent_evaluator
    
    return None


def find_config_file(task_dir: str) -> Optional[str]:
    """Find config.yaml in the task directory."""
    # Try common config names
    for config_name in ["config.yaml", "config_phase_1.yaml", "config_phase_2.yaml"]:
        config_path = os.path.join(task_dir, config_name)
        if os.path.isfile(config_path):
            return config_path
    return None


def _llm_analyze_evaluator(evaluator_code: str, task_description: str, api_key: str, api_base: str, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Use LLM reasoning to analyze evaluator code and determine optimization goals.
    
    Args:
        evaluator_code: Full evaluator code
        task_description: Task description from config
        api_key: API key for LLM
        api_base: API base URL
        model: Model name (defaults to env var or "gpt-5")
    """
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("OpenAI SDK not installed") from e
    
    client = OpenAI(api_key=api_key, base_url=api_base, timeout=120, max_retries=3)
    
    # Get model from env var or use default (same priority as coach)
    if model is None:
        model = os.environ.get("ANALYZE_TASK_MODEL") or os.environ.get("COACH_MODEL") or "gpt-5"
    
    # Get truncation limits from env vars (with reasonable defaults)
    task_desc_limit = int(os.environ.get("ANALYZE_TASK_DESC_LIMIT", "800"))
    evaluator_code_limit = int(os.environ.get("ANALYZE_EVALUATOR_CODE_LIMIT", "6000"))
    
    # Check if reasoning model
    OPENAI_REASONING_MODEL_PREFIXES = ("o1-", "o1", "o3-", "o3", "o4-", "gpt-5-", "gpt-5", "gpt-oss-120b", "gpt-oss-20b")
    api_base_lower = (api_base or "").lower()
    is_openai_api = any(api_base_lower.startswith(f"https://{x}") or api_base_lower.startswith(f"http://{x}") 
                        for x in ["api.openai.com", "eu.api.openai.com", "apac.api.openai.com"])
    is_reasoning_model = is_openai_api and model.lower().startswith(OPENAI_REASONING_MODEL_PREFIXES)
    
    prompt = f"""Analyze the evaluator code to understand what matters for optimization.

TASK DESCRIPTION:
{task_description[:task_desc_limit]}

EVALUATOR CODE:
{evaluator_code[:evaluator_code_limit]}

Analyze the code and determine:

1. What is the PRIMARY metric used for scoring/ranking? (the main metric that determines best solution)
2. What is the formula for the primary metric? (one line)
3. List ALL metrics that appear in scoring formulas (used in calculations that affect the final score)
4. List ALL metrics that are returned/logged but NOT used in any scoring formula
5. Task type classification (based on what metrics are used):
   - "quality_optimization": Primary goal is maximizing quality metrics (accuracy, sum, ratio, etc.) - execution time doesn't affect score
   - "performance_optimization": Primary goal is maximizing speed/speedup or minimizing time - execution time IS used in scoring
   - "hybrid": Both quality and performance matter in scoring
6. Optimization priority: Describe WHAT to optimize and in what order (NOT how to implement it)
   - Focus ONLY on the optimization GOAL, not implementation details
   - Example GOOD: "correctness=1.0 required, then maximize speedup"
   - Example BAD: "apply affine transform with cubic interpolation order=3 and constant padding 0"
   - If there's a correctness/validity metric: describe the relationship (e.g., "correctness must be 1.0 first, then optimize primary metric")
   - If no correctness metric: describe what to optimize directly (e.g., "maximize primary metric")
   - Be clear about dependencies and order
   - CRITICAL: Do NOT include any implementation details, parameter values, algorithm names, or method specifications
   - CRITICAL: Only describe WHAT metric to optimize and in what order - let the coach figure out HOW

Return JSON:
{{
  "primary_metric": "metric name",
  "primary_metric_formula": "one-line formula",
  "metrics_used_in_scoring": ["list", "of", "all", "metrics", "in", "formulas"],
  "metrics_logged_only": ["list", "of", "all", "metrics", "not", "in", "scoring"],
  "task_type": "quality_optimization" | "performance_optimization" | "hybrid",
  "optimization_priority": "description of what to optimize and in what order"
}}

Be precise. Analyze the actual code formulas to determine what matters. Don't assume - check what's actually used in calculations."""
    
    if is_reasoning_model:
        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a careful, precise code analyzer. Reply with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": 8192,
            "reasoning_effort": "high",
        }
    else:
        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a careful, precise code analyzer. Reply with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    
    completion = client.chat.completions.create(**kwargs)
    
    # Extract content from response
    message = completion.choices[0].message
    text = (message.content or "").strip()
    
    # For reasoning models, try to extract JSON
    if is_reasoning_model:
        import json as json_lib
        import re as re_lib
        # Try to extract JSON from text
        try:
            json_lib.loads(text)
        except:
            # Find first { and match balanced braces
            brace_count = 0
            start_idx = text.find('{')
            if start_idx >= 0:
                for i in range(start_idx, len(text)):
                    if text[i] == '{':
                        brace_count += 1
                    elif text[i] == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            potential_json = text[start_idx:i+1]
                            try:
                                text = potential_json
                                break
                            except:
                                pass
    
    try:
        result = json.loads(text)
        return result
    except Exception as e:
        return {
            "error": f"Failed to parse LLM response: {e}",
            "raw_response": text[:500],
        }


def extract_task_description(config_path: str) -> str:
    """Extract task description from config.yaml."""
    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        system_message = config.get('prompt', {}).get('system_message', '')
        if system_message:
            # Get truncation limit from env var (with reasonable default)
            desc_limit = int(os.environ.get("ANALYZE_TASK_DESC_EXTRACT_LIMIT", "500"))
            
            # Try to extract the actual task description part
            # Look for markers like "The problem description is:" or "Task:"
            # These are common patterns, not hardcoded assumptions
            desc_markers = [
                "The problem description is:",
                "problem description:",
                "Task:",
                "TASK:",
                "Your task is to",
            ]
            
            for marker in desc_markers:
                idx = system_message.find(marker)
                if idx >= 0:
                    desc = system_message[idx:]
                    # Take up to limit chars or until next major section
                    if len(desc) > desc_limit:
                        # Look for natural break points (generic section markers)
                        break_markers = ["\n\nPERFORMANCE", "\n\nOPTIMIZATION", "\n\nEVALUATION", "\n\nCONSTRAINTS"]
                        for break_marker in break_markers:
                            break_idx = desc.find(break_marker)
                            if break_idx > 0 and break_idx < desc_limit:
                                desc = desc[:break_idx]
                                break
                        else:
                            desc = desc[:desc_limit] + "..."
                    return desc
            
            # Fallback: return first N chars
            return system_message[:desc_limit] + ("..." if len(system_message) > desc_limit else "")
        
        return ""
    except Exception as e:
        return f"Error extracting task description: {e}"




def analyze_task_directory(task_dir: str) -> Dict[str, Any]:
    """Main analysis function."""
    task_dir = os.path.abspath(task_dir)
    
    evaluator_path = find_evaluator_file(task_dir)
    config_path = find_config_file(task_dir)
    
    if not evaluator_path:
        return {
            "error": f"Could not find evaluator.py in {task_dir}",
            "success": False,
        }
    
    if not config_path:
        return {
            "error": f"Could not find config.yaml in {task_dir}",
            "success": False,
        }
    
    # Read evaluator code
    with open(evaluator_path, 'r', encoding='utf-8') as f:
        evaluator_code = f.read()
    
    # Extract task description
    task_description = extract_task_description(config_path)
    
    # Get API credentials (same as coach)
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_APIKEY")
    if not api_key:
        return {
            "error": "OPENAI_API_KEY not set",
            "success": False,
        }
    api_base = os.environ.get("OPENAI_API_BASE") or "https://api.openai.com/v1"
    
    # Get model from env var (optional, will use default if not set)
    model = os.environ.get("ANALYZE_TASK_MODEL") or os.environ.get("COACH_MODEL")
    
    # Use LLM to analyze
    model_display = model or "gpt-5 (default)"
    print(f"🤖 Analyzing evaluator with {model_display}...")
    llm_analysis = _llm_analyze_evaluator(evaluator_code, task_description, api_key, api_base, model=model)
    
    if "error" in llm_analysis:
        return {
            "error": llm_analysis.get("error"),
            "success": False,
            "raw_response": llm_analysis.get("raw_response"),
        }
    
    # Validate required fields
    required_fields = ["task_type", "primary_metric", "optimization_priority"]
    missing_fields = [f for f in required_fields if not llm_analysis.get(f)]
    if missing_fields:
        return {
            "error": f"LLM analysis missing required fields: {missing_fields}",
            "success": False,
            "raw_response": str(llm_analysis),
        }
    
    # Validate task_type is one of the expected values
    task_type = llm_analysis.get("task_type", "").lower()
    if task_type not in ["quality_optimization", "performance_optimization", "hybrid"]:
        # Infer from metrics_used_in_scoring if task_type is invalid
        metrics_used = llm_analysis.get("metrics_used_in_scoring", [])
        metrics_str = " ".join(str(m).lower() for m in metrics_used)
        # Check if performance-related metrics are used
        if any(keyword in metrics_str for keyword in ["time", "speed", "speedup", "runtime", "execution"]):
            task_type = "performance_optimization"
        elif any(keyword in metrics_str for keyword in ["quality", "accuracy", "sum", "ratio", "target"]):
            # If both performance and quality metrics, it's hybrid
            if any(keyword in metrics_str for keyword in ["time", "speed", "speedup"]):
                task_type = "hybrid"
            else:
                task_type = "quality_optimization"
        else:
            task_type = "hybrid"
        llm_analysis["task_type"] = task_type
    
    # Build clean summary focused on understanding, not prescriptive suggestions
    summary = {
        "task_type": task_type,
        "primary_metric": llm_analysis.get("primary_metric", "unknown"),
        "primary_metric_formula": llm_analysis.get("primary_metric_formula", ""),
        "metrics_used_in_scoring": llm_analysis.get("metrics_used_in_scoring", []),
        "metrics_logged_only": llm_analysis.get("metrics_logged_only", []),
        "optimization_priority": llm_analysis.get("optimization_priority", ""),
    }
    
    # Combine all information
    result = {
        "success": True,
        "task_directory": task_dir,
        "evaluator_path": evaluator_path,
        "config_path": config_path,
        "llm_analysis": llm_analysis,
        "task_description": task_description,
        "optimization_summary": summary,
    }
    
    return result


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python analyze_task_optimization.py <task_directory>")
        print("Example: python analyze_task_optimization.py examples/circle_packing")
        sys.exit(1)
    
    task_dir = sys.argv[1]
    
    if not os.path.isdir(task_dir):
        print(f"Error: {task_dir} is not a directory")
        sys.exit(1)
    
    # Analyze
    result = analyze_task_directory(task_dir)
    
    # Determine output path
    output_dir = os.path.join(task_dir, "openevolve_output", "logs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "task_optimization_summary.json")
    
    # Write result
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Analysis complete!")
    print(f"📁 Output written to: {output_path}")
    print()
    print("=" * 80)
    print("OPTIMIZATION SUMMARY")
    print("=" * 80)
    if result.get("success"):
        summary = result.get("optimization_summary", {})
        print(f"Task Type: {summary.get('task_type', 'unknown')}")
        print(f"Primary Metric: {summary.get('primary_metric', 'unknown')}")
        if summary.get('primary_metric_formula'):
            print(f"Formula: {summary.get('primary_metric_formula')}")
        print()
        print("Metrics Used in Scoring:", summary.get("metrics_used_in_scoring", []))
        print("Metrics Logged Only:", summary.get("metrics_logged_only", []))
        print()
        if summary.get('optimization_priority'):
            print("Optimization Priority:")
            print(f"  {summary.get('optimization_priority')}")
    else:
        print(f"❌ Error: {result.get('error', 'Unknown error')}")
    
    print("=" * 80)


if __name__ == "__main__":
    main()

