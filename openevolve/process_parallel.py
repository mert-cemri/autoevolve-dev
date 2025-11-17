"""
Process-based parallel controller for true parallelism
"""

import asyncio
import json
import logging
import multiprocessing as mp
import os
import pickle
import signal
import time
from concurrent.futures import ProcessPoolExecutor, Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openevolve.config import Config
from openevolve.coach_helpers import generate_hint_simple, log_coach_event
from openevolve.database import Program, ProgramDatabase
from openevolve.stagnancy_detector import StagnancyDetector, log_stagnancy_event
from openevolve.utils.metrics_utils import safe_numeric_average

logger = logging.getLogger(__name__)


@dataclass
class SerializableResult:
    """Result that can be pickled and sent between processes"""

    child_program_dict: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    iteration_time: float = 0.0
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    artifacts: Optional[Dict[str, Any]] = None
    iteration: int = 0
    error: Optional[str] = None
    llm_plan: Optional[Dict[str, Any]] = None
    error_status: Optional[str] = None  # "errored", "error_fixed", or None
    retry_count: int = 0  # Number of retry attempts made
    original_error_message: Optional[str] = None  # Original error before retry


def _worker_init(config_dict: dict, evaluation_file: str, parent_env: dict = None) -> None:
    """Initialize worker process with necessary components"""
    import os
    
    # Set environment from parent process
    if parent_env:
        os.environ.update(parent_env)
    
    global _worker_config
    global _worker_evaluation_file
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    # Store config for later use
    # Reconstruct Config object from nested dictionaries
    from openevolve.config import (
        Config,
        DatabaseConfig,
        EvaluatorConfig,
        LLMConfig,
        PromptConfig,
        LLMModelConfig,
    )

    # Reconstruct model objects
    models = [LLMModelConfig(**m) for m in config_dict["llm"]["models"]]
    evaluator_models = [LLMModelConfig(**m) for m in config_dict["llm"]["evaluator_models"]]

    # Create LLM config with models
    llm_dict = config_dict["llm"].copy()
    llm_dict["models"] = models
    llm_dict["evaluator_models"] = evaluator_models
    llm_config = LLMConfig(**llm_dict)

    # Create other configs
    prompt_config = PromptConfig(**config_dict["prompt"])
    database_config = DatabaseConfig(**config_dict["database"])
    evaluator_config = EvaluatorConfig(**config_dict["evaluator"])

    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        database=database_config,
        evaluator=evaluator_config,
        **{
            k: v
            for k, v in config_dict.items()
            if k not in ["llm", "prompt", "database", "evaluator"]
        },
    )
    _worker_evaluation_file = evaluation_file

    # These will be lazily initialized on first use
    _worker_evaluator = None
    _worker_llm_ensemble = None
    _worker_prompt_sampler = None


def _lazy_init_worker_components():
    """Lazily initialize expensive components on first use"""
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    if _worker_llm_ensemble is None:
        from openevolve.llm.ensemble import LLMEnsemble

        _worker_llm_ensemble = LLMEnsemble(_worker_config.llm.models)

    if _worker_prompt_sampler is None:
        from openevolve.prompt.sampler import PromptSampler

        _worker_prompt_sampler = PromptSampler(_worker_config.prompt)

    if _worker_evaluator is None:
        from openevolve.evaluator import Evaluator
        from openevolve.llm.ensemble import LLMEnsemble
        from openevolve.prompt.sampler import PromptSampler

        # Create evaluator-specific components
        evaluator_llm = LLMEnsemble(_worker_config.llm.evaluator_models)
        evaluator_prompt = PromptSampler(_worker_config.prompt)
        evaluator_prompt.set_templates("evaluator_system_message")

        _worker_evaluator = Evaluator(
            _worker_config.evaluator,
            _worker_evaluation_file,
            evaluator_llm,
            evaluator_prompt,
            database=None,  # No shared database in worker
            suffix=getattr(_worker_config, 'file_suffix', '.py'),
        )


def _run_iteration_worker(
    iteration: int, db_snapshot: Dict[str, Any], parent_id: str, inspiration_ids: List[str]
) -> SerializableResult:
    """Run a single iteration in a worker process"""
    try:
        # Lazy initialization
        _lazy_init_worker_components()

        # Reconstruct programs from snapshot
        programs = {pid: Program(**prog_dict) for pid, prog_dict in db_snapshot["programs"].items()}

        parent = programs[parent_id]
        inspirations = [programs[pid] for pid in inspiration_ids if pid in programs]

        # Get parent artifacts if available
        parent_artifacts = db_snapshot["artifacts"].get(parent_id)

        # Get island-specific programs for context
        parent_island = parent.metadata.get("island", db_snapshot["current_island"])
        island_programs = [
            programs[pid] for pid in db_snapshot["islands"][parent_island] if pid in programs
        ]

        # Sort by metrics for top programs
        island_programs.sort(
            key=lambda p: p.metrics.get("combined_score", safe_numeric_average(p.metrics)),
            reverse=True,
        )

        # Use config values for limits instead of hardcoding
        # Programs for LLM display (includes both top and diverse for inspiration)
        programs_for_prompt = island_programs[
            : _worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs
        ]
        # Best programs only (for previous attempts section, focused on top performers)
        best_programs_only = island_programs[: _worker_config.prompt.num_top_programs]

        # Build prompt
        prompt = _worker_prompt_sampler.build_prompt(
            current_program=parent.code,
            parent_program=parent.code,
            program_metrics=parent.metrics,
            previous_programs=[p.to_dict() for p in best_programs_only],
            top_programs=[p.to_dict() for p in programs_for_prompt],
            inspirations=[p.to_dict() for p in inspirations],
            language=_worker_config.language,
            evolution_round=iteration,
            diff_based_evolution=_worker_config.diff_based_evolution,
            program_artifacts=parent_artifacts,
            feature_dimensions=db_snapshot.get("feature_dimensions", []),
        )

        # Inject coach hint if available (only for iterations submitted after hint generation)
        coach_hint = db_snapshot.get("coach_hint")
        coach_hint_generated_at_iter = db_snapshot.get("coach_hint_generated_at_iter")
        
        import logging
        worker_logger = logging.getLogger(__name__)
        
        # Debug: Log what we received in snapshot (to verify hint is passed correctly)
        worker_logger.debug(
            f"🔍 Worker iter {iteration}: snapshot has coach_hint={coach_hint is not None}, "
            f"generated_at={coach_hint_generated_at_iter}"
        )
        
        # Simple logic: if hint exists in snapshot, use it (means this iteration was submitted after hint generation)
        hint_was_used = False
        if coach_hint:
            hint_text = coach_hint.get("hint", "")
            if hint_text:
                hint_was_used = True
                worker_logger.info(
                    f"✅ Coach hint AVAILABLE for iteration {iteration} "
                    f"(hint was generated at iter {coach_hint_generated_at_iter})"
                )
                worker_logger.info(f"   💡 Hint: {hint_text}")
                
                # Inject the hint into the prompt
                stable_iters = coach_hint.get("stagnant_iters", 0)
                best_score = parent.metrics.get("combined_score", safe_numeric_average(parent.metrics))
                
                # Build marked stagnancy section - condition on breakthrough mode
                is_breakthrough_mode = stable_iters >= 20
                
                if is_breakthrough_mode:
                    # Breakthrough mode: emphasize trying fundamental changes while maintaining correctness
                    stagnancy_section = f"""
═══════════════════════════════════════════════════════════════════════════════
🚨 BREAKTHROUGH MODE - LONG STAGNATION DETECTED
═══════════════════════════════════════════════════════════════════════════════

⚠️  CONTEXT:
- Best program unchanged for {stable_iters} iterations (normal threshold: 10) - STUCK in local optimum
- Incremental changes won't work - need FUNDAMENTAL approach change
- Score: {best_score:.4f}

💡 HINT SUGGESTION (FUNDAMENTAL CHANGE):
{hint_text}

🎯 YOUR GOAL:
- CORRECTNESS FIRST: Preserve correctness above all else (broken code scores 0)
- TRY THE HINT: This hint suggests a FUNDAMENTAL change - you should TRY to implement it (not just analyze)
- BREAKTHROUGH NEEDED: Incremental tweaks won't work - need to explore this fundamental direction

💡 IMPLEMENTATION STRATEGY:
1. ANALYZE current code: What is the current approach? What makes it successful but limited?
2. UNDERSTAND hint: The hint suggests a FUNDAMENTAL change (different strategy/algorithm/logic)
   → It mentions SPECIFIC library/function/technique - use the EXACT thing mentioned
   → This is a fundamental change, not incremental - be willing to try it
3. DECIDE STRATEGY based on ACTUAL CODE:
   → If hint suggests completely different approach → Consider REPLACING current approach with the hint's direction
   → If hint suggests complementary fundamental change → ADD it as a new major component
   → Base decision on what ACTUALLY exists in code, not assumptions
4. PRESERVE CORRECTNESS: Keep correctness-critical parts, but be willing to change the core approach
5. TRY IT: Implement the hint's SPECIFIC fundamental change
   → Use the EXACT library/function/technique mentioned
   → This is breakthrough mode - TRY the fundamental change suggested
   → CRITICAL: Think through your implementation carefully - ensure correctness is preserved and improvements are achieved

⚠️  AVOID:
- Being too conservative (incremental tweaks won't work here)
- Assuming current approach must be kept (fundamental change needed)
- Sacrificing correctness (still preserve correctness, but try the fundamental change)

═══════════════════════════════════════════════════════════════════════════════
"""
                else:
                    # Normal stagnation: standard guidance
                    stagnancy_section = f"""
═══════════════════════════════════════════════════════════════════════════════
⚠️  STAGNANCY DETECTED - BREAKTHROUGH OPPORTUNITY
═══════════════════════════════════════════════════════════════════════════════

Context:
- Best program stable for {stable_iters} iterations (score: {best_score:.4f})
- NO GAINS happening - consider exploring the hint suggestion below to potentially achieve BREAKTHROUGH improvements

💡 HINT SUGGESTION:
{hint_text}

⚠️  IMPORTANT: This hint is a PROPOSAL/SUGGESTION to explore, NOT a command. Analyze first before implementing.

🎯 YOUR GOAL:
- CORRECTNESS FIRST: Preserve correctness above all else (broken code scores 0)
- BREAKTHROUGH IMPROVEMENT: Consider exploring the hint suggestion to potentially achieve BREAKTHROUGH gains in the primary metric
- ANALYZE FIRST: Identify what makes best program successful, then decide if/how to explore the hint

💡 EXPLORATION STRATEGY:
1. ANALYZE current code: What optimizations/approaches are currently in the code? What makes them successful?
2. UNDERSTAND hint: The hint is SPECIFIC - it mentions exact libraries/functions/techniques (e.g., "scipy.optimize functions", "float32 data types", "scipy.signal functions", "numpy vectorized operations")
   → Identify what SPECIFIC thing the hint suggests (e.g., if hint says "float32", it means use float32 dtype)
   → The hint is SPECIFIC for a reason - use the EXACT thing mentioned
3. DECIDE STRATEGY based on ACTUAL CODE: 
   → CRITICAL: PRESERVE existing optimizations - don't replace working code
   → Analyze what exists NOW (code may have changed due to parallel execution)
   → Think carefully: Will applying this hint preserve existing improvements? Will it improve the primary metric?
   → If hint direction complements existing approach → ADD/ENHANCE it with the SPECIFIC thing mentioned (preserve existing code)
   → If hint direction conflicts with existing approach → Only consider REPLACING if it achieves breakthrough AND preserves correctness
   → If hint direction is new → ADD it as a new optimization path using the SPECIFIC thing mentioned
   → Base decision on what ACTUALLY exists in code, not assumptions
   → Consider carefully: Ensure your implementation preserves existing optimizations and improves the primary metric
4. PRESERVE CORRECTNESS: Keep parts that ensure correctness - broken code scores 0
5. EXPLORE: Apply the hint's SPECIFIC optimization direction to the current codebase appropriately
   → Use the EXACT library/function/technique mentioned in the hint (e.g., if hint says "float32", use float32; if hint says "scipy.optimize", use scipy.optimize)
   → The hint is SPECIFIC - implement the SPECIFIC thing it suggests
   → CRITICAL: Think through your implementation - ensure it preserves existing optimizations and improves the primary metric

⚠️  AVOID:
- Following hint blindly without analyzing current code
- Assuming what code exists (analyze actual code, not best program snapshot)
- Sacrificing correctness for improvements
- Minor tweaks that won't lead to meaningful gains
- Making decisions based on outdated assumptions about code state

═══════════════════════════════════════════════════════════════════════════════
"""
                # Prepend to user message
                prompt["user"] = stagnancy_section + "\n" + prompt["user"]
                worker_logger.info(f"💡 Coach hint INJECTED into prompt at iteration {iteration}")
            else:
                worker_logger.error(
                    f"❌ ERROR: Iteration {iteration} has coach_hint structure but hint text is empty! "
                    f"(generated at iter {coach_hint_generated_at_iter})"
                )

        iteration_start = time.time()

        # Generate code modification (sync wrapper for async)
        try:
            llm_response = asyncio.run(
                _worker_llm_ensemble.generate_with_context(
                    system_message=prompt["system"],
                    messages=[{"role": "user", "content": prompt["user"]}],
                )
            )
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return SerializableResult(error=f"LLM generation failed: {str(e)}", iteration=iteration)

        # Check for None response
        if llm_response is None:
            return SerializableResult(error="LLM returned None response", iteration=iteration)

        # Extract optional PLAN line (single-line JSON) if present
        def _extract_plan(text: str):
            """Extract PLAN JSON from LLM response, robust to missing/malformed PLAN"""
            import json
            try:
                for line in text.splitlines():
                    s = line.strip()
                    if s.startswith("PLAN:"):
                        payload = s[len("PLAN:"):].strip()
                        if payload:
                            try:
                                return json.loads(payload)
                            except json.JSONDecodeError:
                                # If JSON parsing fails, return raw payload as dict
                                return {"raw": payload}
                return None
            except Exception:
                return None

        llm_plan = _extract_plan(llm_response)

        # Parse response based on evolution mode
        if _worker_config.diff_based_evolution:
            from openevolve.utils.code_utils import extract_diffs, apply_diff, format_diff_summary

            diff_blocks = extract_diffs(llm_response)
            if not diff_blocks:
                return SerializableResult(
                    error=f"No valid diffs found in response", iteration=iteration
                )

            child_code = apply_diff(parent.code, llm_response)
            changes_summary = format_diff_summary(diff_blocks)
        else:
            from openevolve.utils.code_utils import parse_full_rewrite

            new_code = parse_full_rewrite(llm_response, _worker_config.language)
            if not new_code:
                return SerializableResult(
                    error=f"No valid code found in response", iteration=iteration
                )

            child_code = new_code
            changes_summary = "Full rewrite"

        # Check code length
        if len(child_code) > _worker_config.max_code_length:
            return SerializableResult(
                error=f"Generated code exceeds maximum length ({len(child_code)} > {_worker_config.max_code_length})",
                iteration=iteration,
            )

        # Evaluate the child program
        import uuid

        child_id = str(uuid.uuid4())
        child_metrics = asyncio.run(_worker_evaluator.evaluate_program(child_code, child_id))
        
        # Ensure child_metrics is not None
        if child_metrics is None:
            child_metrics = {}

        # Get artifacts
        artifacts = _worker_evaluator.get_pending_artifacts(child_id)

        # Helper function to detect errors generically (not hardcoded)
        def _has_error(metrics: Optional[Dict[str, Any]], artifacts: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
            """Detect if there's an error - returns (has_error, error_message)"""
            # Handle None inputs
            if metrics is None:
                metrics = {}
            if artifacts is None:
                artifacts = {}
            
            # Check for explicit error indicators in metrics
            # Note: evaluator returns {"error": 0.0} on failure, so we check if key exists
            if "error" in metrics:
                error_val = metrics.get("error")
                # Error key exists - check if it indicates an error (0.0 means error, truthy also means error)
                if error_val == 0.0 or (error_val and str(error_val) != "0.0"):
                    error_msg = str(error_val) if error_val != 0.0 else "Error occurred (error=0.0)"
                    # Enhance with stderr if available
                    if artifacts.get("stderr"):
                        stderr_str = str(artifacts.get("stderr"))
                        if stderr_str and stderr_str not in error_msg:
                            error_msg += f"\nSTDERR: {stderr_str[:500]}"
                    return True, error_msg
            
            # Check for success=False (some evaluators use this pattern)
            if "success" in metrics:
                success_val = metrics.get("success")
                if success_val is False or (isinstance(success_val, (int, float)) and success_val == 0.0):
                    error_msg = metrics.get("error") or metrics.get("error_message") or "Success is False"
                    # Enhance with stderr if available
                    if artifacts.get("stderr"):
                        stderr_str = str(artifacts.get("stderr"))
                        if stderr_str and stderr_str not in error_msg:
                            error_msg += f"\nSTDERR: {stderr_str[:500]}"
                    return True, error_msg
            
            # Check for error_type in metrics or artifacts
            error_type = metrics.get("error_type") or artifacts.get("error_type")
            if error_type:
                error_msg = metrics.get("error_message") or artifacts.get("error") or artifacts.get("stderr") or str(error_type)
                # Enhance with stderr if available
                if artifacts.get("stderr"):
                    stderr_str = str(artifacts.get("stderr"))
                    if stderr_str and stderr_str not in error_msg:
                        error_msg += f"\nSTDERR: {stderr_str[:500]}"
                return True, error_msg
            
            # Check for error_message in metrics or artifacts
            error_message = metrics.get("error_message") or artifacts.get("stderr")
            if error_message:
                error_msg = str(error_message)
                # Enhance with stderr if available
                if artifacts.get("stderr"):
                    stderr_str = str(artifacts.get("stderr"))
                    if stderr_str and stderr_str != error_msg:
                        error_msg += f"\nSTDERR: {stderr_str[:500]}"
                return True, error_msg
            
            # Check for correctness failures (generic - not hardcoded)
            correctness_keys = ["correctness_score", "correctness", "is_valid", "validity", "valid"]
            is_correctness_error = False
            correctness_key = None
            correctness_val = None
            for key in correctness_keys:
                val = metrics.get(key)
                if val is not None:
                    if isinstance(val, bool) and not val:
                        is_correctness_error = True
                        correctness_key = key
                        correctness_val = val
                        break
                    if isinstance(val, (int, float)) and val < 0.9:
                        is_correctness_error = True
                        correctness_key = key
                        correctness_val = val
                        break
            
            if is_correctness_error:
                # Build enhanced error message for correctness errors
                error_msg = f"{correctness_key} is {correctness_val}"
                if isinstance(correctness_val, (int, float)) and correctness_val < 0.9:
                    error_msg += f" (< 0.9 threshold)"
                
                # Include all metrics for correctness errors (very helpful for debugging)
                relevant_metrics = {k: v for k, v in metrics.items() if k not in ["error", "error_type", "error_message"]}
                if relevant_metrics:
                    metrics_str = ", ".join([f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}" 
                                            for k, v in list(relevant_metrics.items())[:10]])  # Limit to first 10
                    error_msg += f"\nALL METRICS: {metrics_str}"
                
                # Include stderr if available (often has validation details)
                if artifacts.get("stderr"):
                    stderr_str = str(artifacts.get("stderr"))
                    if stderr_str:
                        error_msg += f"\nSTDERR: {stderr_str[:500]}"
                
                return True, error_msg
            
            # Check for timeout
            if metrics.get("timeout") or artifacts.get("timeout"):
                return True, "Timeout occurred"
            
            return False, ""

        # Check for errors and retry if enabled
        has_err, error_msg = _has_error(child_metrics, artifacts)
        # Ensure error_msg is a string
        if error_msg is None:
            error_msg = "Unknown error"
        retry_count = 0
        max_retries = getattr(_worker_config.prompt, "max_error_retries", 1)
        enable_retry = getattr(_worker_config.prompt, "enable_error_retry", False)
        original_error_message = error_msg if has_err else None
        error_status = None  # Will be set to "errored" or "error_fixed"
        
        while has_err and enable_retry and retry_count < max_retries:
            retry_count += 1
            error_msg_safe = str(error_msg)[:100] if error_msg else "Unknown error"
            worker_logger.warning(
                f"⚠️  ERROR DETECTED at iteration {iteration}, attempt {retry_count}/{max_retries}: {error_msg_safe}"
            )
            worker_logger.info(f"🔄 RETRYING with error context...")
            
            # Detect if this is a correctness error (for better prompt guidance)
            is_correctness_error = False
            correctness_keys = ["correctness_score", "correctness", "is_valid", "validity", "valid"]
            for key in correctness_keys:
                val = child_metrics.get(key) if child_metrics else None
                if val is not None:
                    if isinstance(val, bool) and not val:
                        is_correctness_error = True
                        break
                    if isinstance(val, (int, float)) and val < 0.9:
                        is_correctness_error = True
                        break
            
            # Build fix prompt with error context - include ALL information from evaluator
            error_context = f"""
═══════════════════════════════════════════════════════════════════════════════
🚨 ERROR DETECTED - FIX REQUIRED
═══════════════════════════════════════════════════════════════════════════════

The previous code attempt failed with an error. Please fix the code to resolve this error.

ERROR DETAILS:
{error_msg}

"""
            
            # Add ALL metrics (complete context from evaluator)
            if child_metrics:
                metrics_lines = []
                for k, v in child_metrics.items():
                    if isinstance(v, (int, float)):
                        metrics_lines.append(f"  {k}: {v:.6f}")
                    else:
                        metrics_lines.append(f"  {k}: {v}")
                if metrics_lines:
                    error_context += f"ALL METRICS FROM EVALUATOR:\n" + "\n".join(metrics_lines) + "\n\n"
            
            # Add ALL artifacts (complete context from evaluator - includes stderr, stdout, traceback, validation details, etc.)
            if artifacts:
                artifact_lines = []
                total_artifact_size = 0
                max_total_size = 3000  # Limit total artifacts to avoid token limits
                
                for key, value in artifacts.items():
                    if value is None:
                        continue
                    
                    value_str = str(value)
                    # Limit individual artifact size
                    if len(value_str) > 1000:
                        value_str = value_str[:1000] + "... (truncated)"
                    
                    # Check if adding this would exceed total limit
                    if total_artifact_size + len(value_str) > max_total_size:
                        artifact_lines.append(f"  ... (additional artifacts truncated due to size limit)")
                        break
                    
                    artifact_lines.append(f"  {key}:")
                    # Format multi-line artifacts nicely
                    if "\n" in value_str:
                        artifact_lines.append(f"    ```\n{value_str}\n    ```")
                    else:
                        artifact_lines.append(f"    {value_str}")
                    artifact_lines.append("")  # Empty line between artifacts
                    
                    total_artifact_size += len(value_str)
                
                if artifact_lines:
                    error_context += f"ALL ARTIFACTS FROM EVALUATOR (stderr, stdout, traceback, validation details, etc.):\n" + "\n".join(artifact_lines) + "\n"
            
            # Ensure child_code is safe to use
            child_code_safe = str(child_code) if child_code else "# No code available"
            
            # Build task instructions based on error type
            if is_correctness_error:
                task_instructions = """YOUR TASK (CORRECTNESS ERROR):
- Fix the correctness issue in the code below
- The code runs but produces incorrect output
- Check the artifacts section above (stderr, stdout) for validation details and error messages
- Review the logic, algorithm, or calculations carefully
- Ensure the output matches expected results
- Keep the intended improvements from the original attempt
- CRITICAL: Focus on fixing the logic/algorithm, not just syntax"""
            else:
                task_instructions = """YOUR TASK:
- Fix the error in the code below
- Ensure correctness is preserved
- Keep the intended improvements from the original attempt"""
            
            error_context += f"""
{task_instructions}

CURRENT CODE (WITH ERROR):
```python
{child_code_safe}
```

Please provide the FIXED code that resolves the error above.
═══════════════════════════════════════════════════════════════════════════════
"""
            
            # Retry LLM generation with error context
            # IMPORTANT: Preserve original prompt["user"] (contains hint if available) and prepend error context
            try:
                # Preserve original user prompt (contains hint context if hint was used)
                original_user_prompt = prompt.get("user", "")
                # Prepend error context to original prompt (hint context preserved)
                combined_user_prompt = error_context + "\n\n" + original_user_prompt
                
                fix_prompt = {
                    "system": prompt["system"],
                    "user": combined_user_prompt
                }
                
                worker_logger.info(f"📝 Calling LLM for error fix (attempt {retry_count})...")
                fixed_llm_response = asyncio.run(
                    _worker_llm_ensemble.generate_with_context(
                        system_message=fix_prompt["system"],
                        messages=[{"role": "user", "content": fix_prompt["user"]}],
                    )
                )
                
                if fixed_llm_response is None:
                    worker_logger.error(f"❌ LLM returned None on retry {retry_count}")
                    break
                
                # Parse fixed code using EXACTLY the same logic as normal evolution (non-brittle)
                try:
                    if _worker_config.diff_based_evolution:
                        from openevolve.utils.code_utils import extract_diffs, apply_diff
                        diff_blocks = extract_diffs(fixed_llm_response)
                        if diff_blocks:
                            child_code = apply_diff(child_code, fixed_llm_response)
                            worker_logger.info(f"✅ Parsed fixed code using diff parsing")
                        else:
                            worker_logger.warning(f"⚠️  No valid diffs in retry response")
                            break
                    else:
                        from openevolve.utils.code_utils import parse_full_rewrite
                        fixed_code = parse_full_rewrite(fixed_llm_response, _worker_config.language)
                        if fixed_code and fixed_code.strip():
                            child_code = fixed_code
                            worker_logger.info(f"✅ Parsed fixed code using full rewrite parsing")
                        else:
                            worker_logger.warning(f"⚠️  No valid code in retry response")
                            break
                except Exception as e:
                    worker_logger.error(f"❌ Error parsing retry response: {e}")
                    break
                
                # Check code length
                if len(child_code) > _worker_config.max_code_length:
                    worker_logger.warning(f"⚠️  Fixed code exceeds max length")
                    break
                
                # Re-evaluate fixed code
                worker_logger.info(f"🔍 Re-evaluating fixed code...")
                fixed_child_id = str(uuid.uuid4())
                child_metrics = asyncio.run(_worker_evaluator.evaluate_program(child_code, fixed_child_id))
                artifacts = _worker_evaluator.get_pending_artifacts(fixed_child_id)
                
                # Ensure child_metrics is not None
                if child_metrics is None:
                    child_metrics = {}
                
                # Check if error is fixed
                has_err, error_msg = _has_error(child_metrics, artifacts)
                if error_msg is None:
                    error_msg = "Unknown error"
                if not has_err:
                    worker_logger.info(f"✅ ERROR FIXED on retry {retry_count}! Using fixed code.")
                    child_id = fixed_child_id
                    llm_response = fixed_llm_response  # Update to show fixed response
                    changes_summary = f"{changes_summary} (fixed on retry {retry_count})"
                    error_status = "error_fixed"
                    break
                else:
                    error_msg_safe = str(error_msg)[:100] if error_msg else "Unknown error"
                    worker_logger.warning(f"⚠️  Error still present after retry {retry_count}: {error_msg_safe}")
                    
            except Exception as e:
                worker_logger.error(f"❌ Retry {retry_count} failed with exception: {e}")
                break
        
        # Set error status
        if has_err:
            error_msg_safe = str(error_msg)[:100] if error_msg else "Unknown error"
            if retry_count > 0:
                error_status = "errored"  # Had retries but still errored
                worker_logger.warning(f"❌ All {retry_count} retry attempts failed. Proceeding with original error.")
            else:
                error_status = "errored"  # Error detected but no retries attempted (disabled or not enabled)
                if not enable_retry:
                    worker_logger.debug(f"⚠️  Error detected but retry disabled: {error_msg_safe}")

        # Create child program
        child_program = Program(
            id=child_id,
            code=child_code,
            language=_worker_config.language,
            parent_id=parent.id,
            generation=parent.generation + 1,
            metrics=child_metrics,
            iteration_found=iteration,
            metadata={
                "changes": changes_summary,
                "parent_metrics": parent.metrics,
                "island": parent_island,
                "retry_count": retry_count if retry_count > 0 else None,
            },
        )

        iteration_time = time.time() - iteration_start

        return SerializableResult(
            child_program_dict=child_program.to_dict(),
            parent_id=parent.id,
            iteration_time=iteration_time,
            prompt=prompt,
            llm_response=llm_response,
            artifacts=artifacts,
            iteration=iteration,
            llm_plan=llm_plan,
            error_status=error_status,
            retry_count=retry_count,
            original_error_message=original_error_message,
        )

    except Exception as e:
        logger.exception(f"Error in worker iteration {iteration}")
        return SerializableResult(error=str(e), iteration=iteration)


class ProcessParallelController:
    """Controller for process-based parallel evolution"""

    def __init__(self, config: Config, evaluation_file: str, database: ProgramDatabase, evolution_tracer=None, file_suffix: str = ".py"):
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        self.evolution_tracer = evolution_tracer
        self.file_suffix = file_suffix

        self.executor: Optional[ProcessPoolExecutor] = None
        self.shutdown_event = mp.Event()
        self.early_stopping_triggered = False

        # Number of worker processes
        self.num_workers = config.evaluator.parallel_evaluations
        self.num_islands = config.database.num_islands

        # Stagnancy detection
        try:
            stagnancy_window = getattr(getattr(config, "coach", None), "window", 10) if hasattr(config, "coach") else 10
            self.stagnancy_detector = StagnancyDetector(window_size=stagnancy_window)
            logger.info(f"Stagnancy detector initialized (window_size={stagnancy_window})")
        except Exception as e:
            logger.warning(f"Failed to initialize stagnancy detector: {e}, using default window=10")
            self.stagnancy_detector = StagnancyDetector(window_size=10)

        # Coach state (hint generation)
        self._coach_hint: Optional[Dict[str, Any]] = None
        self._coach_hint_generated_at_iter: Optional[int] = None
        self._coach_hint_iters: int = getattr(getattr(config, "coach", None), "hint_iters", 3) if hasattr(config, "coach") else 3
        self._hint_remaining_uses: int = 0  # Track how many more submissions should get this hint
        self._iterations_with_hint: dict[int, Dict[str, Any]] = {}  # Track which iterations received hints: {iteration: {hint_info}}

    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled"""
        # Manual serialization to handle nested objects properly

        # The asdict() call itself triggers the deepcopy which tries to serialize novelty_llm. Remove it first.
        config.database.novelty_llm = None
        
        return {
            "llm": {
                "models": [asdict(m) for m in config.llm.models],
                "evaluator_models": [asdict(m) for m in config.llm.evaluator_models],
                "api_base": config.llm.api_base,
                "api_key": config.llm.api_key,
                "temperature": config.llm.temperature,
                "top_p": config.llm.top_p,
                "max_tokens": config.llm.max_tokens,
                "timeout": config.llm.timeout,
                "retries": config.llm.retries,
                "retry_delay": config.llm.retry_delay,
            },
            "prompt": asdict(config.prompt),
            "database": asdict(config.database),
            "evaluator": asdict(config.evaluator),
            "max_iterations": config.max_iterations,
            "checkpoint_interval": config.checkpoint_interval,
            "log_level": config.log_level,
            "log_dir": config.log_dir,
            "random_seed": config.random_seed,
            "diff_based_evolution": config.diff_based_evolution,
            "max_code_length": config.max_code_length,
            "language": config.language,
            "file_suffix": self.file_suffix,
        }

    def start(self) -> None:
        """Start the process pool"""
        # Convert config to dict for pickling
        # We need to be careful with nested dataclasses
        config_dict = self._serialize_config(self.config)

        # Pass current environment to worker processes
        import os
        current_env = dict(os.environ)
        
        # Create process pool with initializer
        self.executor = ProcessPoolExecutor(
            max_workers=self.num_workers,
            initializer=_worker_init,
            initargs=(config_dict, self.evaluation_file, current_env),
        )

        logger.info(f"Started process pool with {self.num_workers} processes")

    def stop(self) -> None:
        """Stop the process pool"""
        self.shutdown_event.set()

        if self.executor:
            self.executor.shutdown(wait=True)
            self.executor = None

        logger.info("Stopped process pool")

    def request_shutdown(self) -> None:
        """Request graceful shutdown"""
        logger.info("Graceful shutdown requested...")
        self.shutdown_event.set()

    def _create_database_snapshot(self) -> Dict[str, Any]:
        """Create a serializable snapshot of the database state"""
        # Only include necessary data for workers
        # Include coach hint ONLY if we have remaining uses (ensures next hint_iters submissions get it)
        # CRITICAL: This is called from main thread only, so no race conditions, but we still
        # need to ensure exactly hint_iters workers get the hint
        include_hint = False
        coach_hint_copy = None
        
        if self._coach_hint is not None and self._hint_remaining_uses > 0:
            include_hint = True
            # Copy hint BEFORE decrementing/clearing (so we have the hint even if we clear it)
            import copy
            coach_hint_copy = copy.deepcopy(self._coach_hint)
            # Store remaining uses before decrementing (for logging)
            uses_before = self._hint_remaining_uses
            # Get generated_at_iter with fallback to hint dict (defensive programming)
            hint_gen_iter = self._coach_hint_generated_at_iter
            if hint_gen_iter is None and coach_hint_copy:
                # Fallback: try to get from hint dict itself (shouldn't happen, but be defensive)
                hint_gen_iter = coach_hint_copy.get("generated_at_iter")
            # Decrement immediately (atomic operation in Python - GIL ensures thread safety)
            # This ensures exactly hint_iters snapshots will include the hint
            self._hint_remaining_uses -= 1
            logger.debug(
                f"📊 Hint included in snapshot, remaining uses: {uses_before} -> {self._hint_remaining_uses} "
                f"(hint generated at iter {hint_gen_iter})"
            )
            # Clear hint if no more uses remaining
            if self._hint_remaining_uses <= 0:
                logger.info(
                    f"🔄 Coach hint exhausted (all {self._coach_hint_iters} uses consumed, "
                    f"hint was generated at iter {hint_gen_iter})"
                )
                self._coach_hint = None
                self._coach_hint_generated_at_iter = None
                self._hint_remaining_uses = 0
                # Don't clear _iterations_with_hint - iterations that already received hints should still log hint_used
                # The dict stores hint info, so we can log even after hint is cleared
        else:
            hint_gen_iter = None
        
        snapshot = {
            "programs": {pid: prog.to_dict() for pid, prog in self.database.programs.items()},
            "islands": [list(island) for island in self.database.islands],
            "current_island": self.database.current_island,
            "feature_dimensions": self.database.config.feature_dimensions,
            "artifacts": {},  # Will be populated selectively
            "coach_hint": coach_hint_copy,  # Include coach hint copy only if remaining uses > 0
            "coach_hint_generated_at_iter": hint_gen_iter if include_hint else None,
            "coach_hint_iters": self._coach_hint_iters,
        }

        # Include artifacts for programs that might be selected
        # IMPORTANT: This limits artifacts (execution outputs/errors) to first 100 programs only.
        # This does NOT affect program code - all programs are fully serialized above.
        # With max_artifact_bytes=20KB and population_size=1000, artifacts could be 20MB total,
        # which would significantly slow worker process initialization. The limit of 100 keeps
        # artifact data under 2MB while still providing execution context for recent programs.
        # Workers can still evolve properly as they have access to ALL program code.
        for pid in list(self.database.programs.keys())[:100]:
            artifacts = self.database.get_artifacts(pid)
            if artifacts:
                snapshot["artifacts"][pid] = artifacts

        return snapshot

    async def run_evolution(
        self,
        start_iteration: int,
        max_iterations: int,
        target_score: Optional[float] = None,
        checkpoint_callback=None,
    ):
        """Run evolution with process-based parallelism"""
        if not self.executor:
            raise RuntimeError("Process pool not started")

        total_iterations = start_iteration + max_iterations

        logger.info(
            f"Starting process-based evolution from iteration {start_iteration} "
            f"for {max_iterations} iterations (total: {total_iterations})"
        )

        # Track pending futures by island to maintain distribution
        pending_futures: Dict[int, Future] = {}
        island_pending: Dict[int, List[int]] = {i: [] for i in range(self.num_islands)}
        batch_size = min(self.num_workers * 2, max_iterations)

        # Submit initial batch - distribute across islands
        batch_per_island = max(1, batch_size // self.num_islands) if batch_size > 0 else 0
        current_iteration = start_iteration

        # Round-robin distribution across islands
        for island_id in range(self.num_islands):
            for _ in range(batch_per_island):
                if current_iteration < total_iterations:
                    future = self._submit_iteration(current_iteration, island_id)
                    if future:
                        pending_futures[current_iteration] = future
                        island_pending[island_id].append(current_iteration)
                    current_iteration += 1

        next_iteration = current_iteration
        completed_iterations = 0

        # Island management
        programs_per_island = self.config.database.programs_per_island or max(1, max_iterations // (self.config.database.num_islands * 10))
        current_island_counter = 0

        # Early stopping tracking
        early_stopping_enabled = self.config.early_stopping_patience is not None
        if early_stopping_enabled:
            best_score = float("-inf")
            iterations_without_improvement = 0
            logger.info(
                f"Early stopping enabled: patience={self.config.early_stopping_patience}, "
                f"threshold={self.config.convergence_threshold}, "
                f"metric={self.config.early_stopping_metric}"
            )
        else:
            logger.info("Early stopping disabled")

        # Process results as they complete
        while (
            pending_futures
            and completed_iterations < max_iterations
            and not self.shutdown_event.is_set()
        ):
            # Find completed futures
            completed_iteration = None
            for iteration, future in list(pending_futures.items()):
                if future.done():
                    completed_iteration = iteration
                    break

            if completed_iteration is None:
                await asyncio.sleep(0.01)
                continue

            # Process completed result
            future = pending_futures.pop(completed_iteration)

            try:
                # Use evaluator timeout + buffer to gracefully handle stuck processes
                timeout_seconds = self.config.evaluator.timeout + 30
                result = future.result(timeout=timeout_seconds)

                if result.error:
                    logger.warning(f"Iteration {completed_iteration} error: {result.error}")
                    # Log error to intent_log.jsonl even when iteration fails early
                    try:
                        # Infer log_dir from config or logging handlers (similar to score plotting)
                        log_dir = getattr(self.config, "log_dir", None)
                        if not log_dir:
                            # Try to infer from logging handlers
                            import logging
                            for handler in logging.root.handlers:
                                if isinstance(handler, logging.FileHandler):
                                    log_file = handler.baseFilename
                                    log_dir = os.path.dirname(log_file)
                                    break
                        # If still not found, try to infer from current working directory structure
                        if not log_dir:
                            # Look for any "logs" subdirectory in common output locations
                            cwd = os.getcwd()
                            possible_paths = []
                            # Check current directory and parent for any output/logs structure
                            for base in [cwd, os.path.dirname(cwd)]:
                                # Look for common patterns: */logs, */output/logs
                                for pattern in ["logs", "output/logs"]:
                                    path = os.path.join(base, pattern)
                                    if os.path.isdir(path):
                                        possible_paths.append(path)
                            # Use first found path
                            if possible_paths:
                                log_dir = possible_paths[0]
                        
                        if log_dir:
                            os.makedirs(log_dir, exist_ok=True)
                            intent_log_path = os.path.join(log_dir, "intent_log.jsonl")
                            entry = {
                                "iteration": completed_iteration,
                                "parent_id": result.parent_id if result.parent_id else None,
                                "child_id": None,
                                "intent": result.llm_plan if result.llm_plan is not None else {},
                                "validator_output": {"error": result.error},
                                "primary_metric": "",
                                "primary_metric_delta": 0.0,
                                "timestamp": time.time(),
                            }
                            
                            # Add error retry status if available (always include if attribute exists, even if None/0)
                            if hasattr(result, "error_status"):
                                entry["error_status"] = result.error_status
                            if hasattr(result, "retry_count"):
                                entry["retry_count"] = result.retry_count
                            if hasattr(result, "original_error_message"):
                                entry["original_error_message"] = result.original_error_message
                            
                            with open(intent_log_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    except Exception as e:
                        logger.debug(f"Intent log append failed for error case: {e}")
                elif result.child_program_dict:
                    # Reconstruct program from dict
                    child_program = Program(**result.child_program_dict)

                    # Add to database (will auto-inherit parent's island)
                    # No need to specify target_island - database will handle parent island inheritance
                    self.database.add(child_program, iteration=completed_iteration)

                    # Store artifacts
                    if result.artifacts:
                        self.database.store_artifacts(child_program.id, result.artifacts)
                    
                    # Log intent to intent_log.jsonl
                    try:
                        # Infer log_dir from config or logging handlers (similar to score plotting)
                        log_dir = getattr(self.config, "log_dir", None)
                        if not log_dir:
                            # Try to infer from logging handlers
                            import logging
                            for handler in logging.root.handlers:
                                if isinstance(handler, logging.FileHandler):
                                    log_file = handler.baseFilename
                                    log_dir = os.path.dirname(log_file)
                                    break
                        # If still not found, try common location
                        if not log_dir:
                            # Try to infer from current working directory structure
                            # Look for any "logs" subdirectory in common output locations
                            cwd = os.getcwd()
                            possible_paths = []
                            # Check current directory and parent for any output/logs structure
                            for base in [cwd, os.path.dirname(cwd)]:
                                # Look for common patterns: */logs, */output/logs
                                for pattern in ["logs", "output/logs"]:
                                    path = os.path.join(base, pattern)
                                    if os.path.isdir(path):
                                        possible_paths.append(path)
                            # Use first found path
                            if possible_paths:
                                log_dir = possible_paths[0]
                        
                        if log_dir:
                            os.makedirs(log_dir, exist_ok=True)
                            intent_log_path = os.path.join(log_dir, "intent_log.jsonl")
                            
                            # Build validator_output: include metrics and error info from artifacts
                            validator_output = child_program.metrics.copy() if child_program.metrics else {}
                            if result.artifacts:
                                # Extract error info from artifacts (general, no hardcoding)
                                error_message = None
                                if "error" in result.artifacts:
                                    error_message = str(result.artifacts["error"])
                                elif "stderr" in result.artifacts:
                                    error_message = str(result.artifacts["stderr"])
                                # Also check for any key that might contain error message
                                if not error_message:
                                    for key in ["error_message", "exception", "failure_reason"]:
                                        if key in result.artifacts:
                                            error_message = str(result.artifacts[key])
                                            break
                                
                                if error_message:
                                    validator_output["error_message"] = error_message
                                
                                if "traceback" in result.artifacts:
                                    validator_output["error_traceback"] = str(result.artifacts["traceback"])
                                
                                # Extract error type if available
                                if "error_type" in result.artifacts:
                                    validator_output["error_type"] = str(result.artifacts["error_type"])
                                elif error_message:
                                    # Try to infer error type from error message
                                    import re
                                    error_type_match = re.search(r'^(\w+Error|\w+Exception|TimeoutError|Timeout)', error_message)
                                    if not error_type_match and "traceback" in result.artifacts:
                                        traceback_str = str(result.artifacts["traceback"])
                                        error_type_match = re.search(r'(\w+Error|\w+Exception|TimeoutError):', traceback_str)
                                    if error_type_match:
                                        validator_output["error_type"] = error_type_match.group(1)
                            
                            # Calculate primary_metric and primary_metric_delta
                            # Only set if explicitly in metadata - don't guess/assume
                            primary_metric = ""
                            primary_metric_delta = 0.0
                            try:
                                # Only use primary metric if explicitly set in metadata
                                # Don't infer/guess - let the coach determine from full validator_output
                                primary_metric = child_program.metadata.get("primary_metric", "")
                                primary_metric_delta = child_program.metadata.get("primary_metric_delta", 0.0)
                                
                                # If primary_metric is set, calculate delta if we have parent
                                if primary_metric and result.parent_id:
                                    parent_program = self.database.get(result.parent_id)
                                    if parent_program and parent_program.metrics:
                                        parent_val = parent_program.metrics.get(primary_metric, 0.0)
                                        child_val = child_program.metrics.get(primary_metric, 0.0)
                                        if isinstance(parent_val, (int, float)) and isinstance(child_val, (int, float)):
                                            primary_metric_delta = child_val - parent_val
                            except Exception:
                                pass  # If calculation fails, use defaults (empty string, 0.0)
                            
                            entry = {
                                "iteration": completed_iteration,
                                "parent_id": result.parent_id,
                                "child_id": child_program.id,
                                "intent": result.llm_plan if result.llm_plan is not None else {},
                                "validator_output": validator_output,
                                "primary_metric": primary_metric,
                                "primary_metric_delta": primary_metric_delta,
                                "timestamp": time.time(),
                            }
                            
                            # Add error retry status if available (always include if attribute exists, even if None/0)
                            if hasattr(result, "error_status"):
                                entry["error_status"] = result.error_status
                            if hasattr(result, "retry_count"):
                                entry["retry_count"] = result.retry_count
                            if hasattr(result, "original_error_message"):
                                entry["original_error_message"] = result.original_error_message
                            with open(intent_log_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    except Exception as e:
                        logger.debug(f"Intent log append failed: {e}")
                    
                    # Log evolution trace
                    if self.evolution_tracer:
                        # Retrieve parent program for trace logging
                        parent_program = self.database.get(result.parent_id) if result.parent_id else None
                        if parent_program:
                            # Determine island ID
                            island_id = child_program.metadata.get("island", self.database.current_island)
                            
                            self.evolution_tracer.log_trace(
                                iteration=completed_iteration,
                                parent_program=parent_program,
                                child_program=child_program,
                                prompt=result.prompt,
                                llm_response=result.llm_response,
                                artifacts=result.artifacts,
                                island_id=island_id,
                                metadata={
                                    "iteration_time": result.iteration_time,
                                    "changes": child_program.metadata.get("changes", ""),
                                }
                            )

                    # Log prompts
                    if result.prompt:
                        self.database.log_prompt(
                            template_key=(
                                "full_rewrite_user"
                                if not self.config.diff_based_evolution
                                else "diff_user"
                            ),
                            program_id=child_program.id,
                            prompt=result.prompt,
                            responses=[result.llm_response] if result.llm_response else [],
                        )

                    # Island management
                    if (
                        completed_iteration > start_iteration
                        and current_island_counter >= programs_per_island
                    ):
                        self.database.next_island()
                        current_island_counter = 0
                        logger.debug(f"Switched to island {self.database.current_island}")

                    current_island_counter += 1
                    self.database.increment_island_generation()

                    # Check migration
                    if self.database.should_migrate():
                        logger.info(f"Performing migration at iteration {completed_iteration}")
                        self.database.migrate_programs()
                        self.database.log_island_status()

                    # Log progress
                    logger.info(
                        f"Iteration {completed_iteration}: "
                        f"Program {child_program.id} "
                        f"(parent: {result.parent_id}) "
                        f"completed in {result.iteration_time:.2f}s"
                    )

                    if child_program.metrics:
                        metrics_str = ", ".join(
                            [
                                f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                                for k, v in child_program.metrics.items()
                            ]
                        )
                        logger.info(f"Metrics: {metrics_str}")

                        # Check if this is the first program without combined_score
                        if not hasattr(self, "_warned_about_combined_score"):
                            self._warned_about_combined_score = False

                        if (
                            "combined_score" not in child_program.metrics
                            and not self._warned_about_combined_score
                        ):
                            avg_score = safe_numeric_average(child_program.metrics)
                            logger.warning(
                                f"⚠️  No 'combined_score' metric found in evaluation results. "
                                f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                                f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                                f"metric that properly weights different aspects of program performance."
                            )
                            self._warned_about_combined_score = True

                    # Check if this iteration used a hint (log prominently in main log for visibility)
                    if completed_iteration in self._iterations_with_hint:
                        hint_info = self._iterations_with_hint[completed_iteration]
                        hint_gen_iter = hint_info.get("hint_generated_at_iter")
                        hint_text = hint_info.get("hint", "")
                        logger.info(
                            f"✅✅✅ Iteration {completed_iteration} COMPLETED - USED HINT from iter {hint_gen_iter} ✅✅✅"
                        )
                        logger.info(
                            f"   💡 Hint used: {hint_text[:150]}{'...' if len(hint_text) > 150 else ''}"
                        )
                    
                    # Check for new best
                    best_changed = self.database.best_program_id == child_program.id
                    if best_changed:
                        logger.info(
                            f"🌟 New best solution found at iteration {completed_iteration}: "
                            f"{child_program.id}"
                        )

                    # Update stagnancy detection
                    try:
                        current_best_id = getattr(self.database, "best_program_id", None)
                        current_best_score = None
                        if current_best_id and child_program.metrics:
                            # Try to get combined_score, fallback to safe average
                            try:
                                if "combined_score" in child_program.metrics:
                                    current_best_score = float(child_program.metrics["combined_score"])
                                else:
                                    current_best_score = safe_numeric_average(child_program.metrics)
                            except (ValueError, TypeError) as e:
                                logger.debug(f"Could not extract best score for stagnancy detection: {e}")
                                current_best_score = None

                        stagnancy_status = self.stagnancy_detector.update(current_best_id, current_best_score)

                        # Log stagnancy update
                        log_dir = getattr(self.config, "log_dir", None)
                        if not log_dir:
                            # Try to infer from logging handlers
                            root_logger = logging.getLogger()
                            for handler in root_logger.handlers:
                                if isinstance(handler, logging.FileHandler):
                                    log_dir = os.path.dirname(handler.baseFilename)
                                    break
                        
                        # Log to file (silently skip if log_dir not found)
                        if not log_dir:
                            logger.debug("Stagnancy events will not be logged (log_dir not found)")

                        # Determine event type and reason
                        if stagnancy_status["stagnant"]:
                            event_type = "plateau_detected"
                            reason = f"Best program unchanged for {stagnancy_status['stable_iters']} iterations (threshold: {stagnancy_status['window_size']})"
                            logger.warning(
                                f"⚠️  Stagnancy detected at iteration {completed_iteration}: {reason}"
                            )
                            
                            # Generate coach hint when stagnancy is first detected
                            if self._coach_hint_generated_at_iter is None:
                                try:
                                    logger.info(f"📊 Generating coach hint at iteration {completed_iteration}...")
                                    # Infer output_dir from log_dir (for task context only)
                                    output_dir = None
                                    if log_dir:
                                        output_dir = os.path.dirname(log_dir.rstrip(os.sep))
                                    
                                    # Get best program from database (source of truth)
                                    best_program = None
                                    best_program_id = stagnancy_status.get("best_id")
                                    if best_program_id:
                                        best_program = self.database.get(best_program_id)
                                    
                                    hint_result = generate_hint_simple(
                                        stagnancy_status=stagnancy_status,
                                        iteration=completed_iteration,
                                        best_program_id=best_program_id,
                                        best_score=stagnancy_status.get("best_score"),
                                        log_dir=log_dir,
                                        output_dir=output_dir,
                                        config=self.config,
                                        best_program=best_program,
                                    )
                                    
                                    # Only store hint if it's non-empty (LLM may return no_action or stagnant=false)
                                    hint_text = hint_result.get("hint", "").strip()
                                    if hint_text:
                                        self._coach_hint = hint_result
                                        self._coach_hint_generated_at_iter = completed_iteration
                                        self._hint_remaining_uses = self._coach_hint_iters  # Track remaining uses
                                        
                                        # IMPORTANT: The hint will be used by the NEXT hint_iters SUBMISSIONS,
                                        # not specific iteration numbers. This is because:
                                        # 1. Hint generation happens AFTER an iteration completes
                                        # 2. Future iterations may already be submitted/running
                                        # 3. The counter (_hint_remaining_uses) ensures exactly hint_iters
                                        #    future submissions get the hint, regardless of iteration numbers
                                        
                                        # Log hint generation (note: actual usage depends on submission order, not iteration numbers)
                                        log_coach_event(
                                            log_dir,
                                            "hint_generated",
                                            iteration=completed_iteration,
                                            metadata={
                                                "hint": hint_text,
                                                "stagnant_iters": hint_result.get("stagnant_iters"),
                                                "best_id": stagnancy_status.get("best_id"),
                                                "best_score": stagnancy_status.get("best_score"),
                                                "hint_iters": self._coach_hint_iters,
                                                "note": "Hint will be used by next N submissions (not specific iteration numbers, due to parallel execution)",
                                            },
                                        )
                                        logger.info(
                                            f"✅ Coach hint generated at iteration {completed_iteration}: {hint_text[:80]}...\n"
                                            f"   💡 Hint will be given to the next {self._coach_hint_iters} submissions "
                                            f"(submissions happen as iterations complete, so actual iteration numbers may vary)"
                                        )
                                    else:
                                        # LLM returned no_action or stagnant=false, don't store hint
                                        logger.info(
                                            f"ℹ️  Coach returned no_action or stagnant=false at iteration {completed_iteration}, "
                                            f"no hint will be provided"
                                        )
                                except Exception as e:
                                    logger.warning(f"Failed to generate coach hint: {e}")
                        elif best_changed:
                            event_type = "best_changed"
                            reason = "New best program found, stagnancy counter reset"
                            logger.debug(
                                f"Best program changed at iteration {completed_iteration}, "
                                f"resetting stagnancy counter"
                            )
                            
                            # Clear coach hint when best program changes (breakthrough)
                            if self._coach_hint is not None:
                                hint_gen_iter = self._coach_hint_generated_at_iter
                                remaining = self._hint_remaining_uses
                                logger.info(f"🔄 Clearing coach hint at iteration {completed_iteration} (new best found, {remaining} uses remaining)")
                                log_coach_event(
                                    log_dir,
                                    "hint_cleared",
                                    iteration=completed_iteration,
                                    metadata={
                                        "reason": "new_best_program",
                                        "hint_generated_at_iter": hint_gen_iter,
                                        "remaining_uses": remaining,
                                    },
                                )
                                self._coach_hint = None
                                self._coach_hint_generated_at_iter = None
                                self._hint_remaining_uses = 0
                        else:
                            event_type = "monitoring"
                            remaining = stagnancy_status['window_size'] - stagnancy_status['stable_iters']
                            reason = f"Best program unchanged for {stagnancy_status['stable_iters']} iterations (need {remaining} more to trigger stagnation)"

                        # Always log every iteration with full details
                        log_stagnancy_event(
                            log_dir,
                            event_type,
                            stagnancy_status,
                            iteration=completed_iteration,
                            metadata={
                                "best_changed": best_changed,
                                "reason": reason,
                            },
                        )
                    except Exception as e:
                        logger.debug(f"Stagnancy detection failed: {e}")
                    
                    # Log hint_used for iterations that actually received hints (outside stagnancy block to ensure it always runs)
                    # CRITICAL: Track actual hint delivery, not theoretical iteration ranges, since parallel execution
                    # means hints go to the next N submissions, not specific iteration numbers.
                    if log_dir:
                        try:
                            # Check if this iteration actually received a hint (tracked when snapshot was created)
                            if completed_iteration in self._iterations_with_hint:
                                # This iteration actually received a hint in its snapshot
                                hint_info = self._iterations_with_hint[completed_iteration]
                                hint_gen_iter = hint_info.get("hint_generated_at_iter")
                                hint_text = hint_info.get("hint", "")
                                
                                # Get remaining uses (0 if hint was cleared, otherwise current value)
                                remaining_uses = self._hint_remaining_uses if self._coach_hint is not None else 0
                                
                                # Log hint_used event with stored hint info (works even if hint was cleared)
                                log_coach_event(
                                    log_dir,
                                    "hint_used",
                                    iteration=completed_iteration,
                                    metadata={
                                        "hint_generated_at_iter": hint_gen_iter,
                                        "hint": hint_text,
                                        "remaining_uses_at_completion": remaining_uses,
                                        "hint_was_cleared": self._coach_hint is None,
                                    },
                                )
                                
                                # Log to main log for visibility (already logged above, but this is for main log clarity)
                                logger.info(
                                    f"📝 Logged hint_used event: Iteration {completed_iteration} used hint from iter {hint_gen_iter}"
                                )
                                
                                # Remove from tracking dict (already logged)
                                del self._iterations_with_hint[completed_iteration]
                        except Exception as e:
                            logger.debug(f"Hint used logging failed: {e}")

                    # Update score plot
                    try:
                        self._update_score_plot(completed_iteration, child_program)
                    except Exception:
                        pass  # Silently ignore plotting errors

                    # Checkpoint callback
                    # Don't checkpoint at iteration 0 (that's just the initial program)
                    if (
                        completed_iteration > 0
                        and completed_iteration % self.config.checkpoint_interval == 0
                    ):
                        logger.info(
                            f"Checkpoint interval reached at iteration {completed_iteration}"
                        )
                        self.database.log_island_status()
                        if checkpoint_callback:
                            checkpoint_callback(completed_iteration)

                    # Check target score
                    if target_score is not None and child_program.metrics:
                        if ('combined_score' in child_program.metrics and
                            child_program.metrics['combined_score'] >= target_score):
                            logger.info(
                                f"Target score {target_score} reached at iteration {completed_iteration}"
                            )
                            break

                    # Check early stopping
                    if early_stopping_enabled and child_program.metrics:
                        # Get the metric to track for early stopping
                        current_score = None
                        if self.config.early_stopping_metric in child_program.metrics:
                            current_score = child_program.metrics[self.config.early_stopping_metric]
                        elif self.config.early_stopping_metric == "combined_score":
                            # Default metric not found, use safe average (standard pattern)
                            current_score = safe_numeric_average(child_program.metrics)
                        else:
                            # User specified a custom metric that doesn't exist
                            logger.warning(
                                f"Early stopping metric '{self.config.early_stopping_metric}' not found, using safe numeric average"
                            )
                            current_score = safe_numeric_average(child_program.metrics)

                        if current_score is not None and isinstance(current_score, (int, float)):
                            # Check for improvement
                            improvement = current_score - best_score
                            if improvement >= self.config.convergence_threshold:
                                best_score = current_score
                                iterations_without_improvement = 0
                                logger.debug(
                                    f"New best score: {best_score:.4f} (improvement: {improvement:+.4f})"
                                )
                            else:
                                iterations_without_improvement += 1
                                logger.debug(
                                    f"No improvement: {iterations_without_improvement}/{self.config.early_stopping_patience}"
                                )

                            # Check if we should stop
                            if (
                                iterations_without_improvement
                                >= self.config.early_stopping_patience
                            ):
                                self.early_stopping_triggered = True
                                logger.info(
                                    f"🛑 Early stopping triggered at iteration {completed_iteration}: "
                                    f"No improvement for {iterations_without_improvement} iterations "
                                    f"(best score: {best_score:.4f})"
                                )
                                break

            except FutureTimeoutError:
                logger.error(
                    f"⏰ Iteration {completed_iteration} timed out after {timeout_seconds}s "
                    f"(evaluator timeout: {self.config.evaluator.timeout}s + 30s buffer). "
                    f"Canceling future and continuing with next iteration."
                )
                # Cancel the future to clean up the process
                future.cancel()
            except Exception as e:
                logger.error(f"Error processing result from iteration {completed_iteration}: {e}")

            completed_iterations += 1

            # Remove completed iteration from island tracking
            for island_id, iteration_list in island_pending.items():
                if completed_iteration in iteration_list:
                    iteration_list.remove(completed_iteration)
                    break

            # Submit next iterations maintaining island balance
            for island_id in range(self.num_islands):
                if (
                    len(island_pending[island_id]) < batch_per_island
                    and next_iteration < total_iterations
                    and not self.shutdown_event.is_set()
                ):
                    future = self._submit_iteration(next_iteration, island_id)
                    if future:
                        pending_futures[next_iteration] = future
                        island_pending[island_id].append(next_iteration)
                        next_iteration += 1
                        break  # Only submit one iteration per completion to maintain balance

        # Handle shutdown
        if self.shutdown_event.is_set():
            logger.info("Shutdown requested, canceling remaining evaluations...")
            for future in pending_futures.values():
                future.cancel()

        # Log completion reason
        if self.early_stopping_triggered:
            logger.info("✅ Evolution completed - Early stopping triggered due to convergence")
        elif self.shutdown_event.is_set():
            logger.info("✅ Evolution completed - Shutdown requested")
        else:
            logger.info("✅ Evolution completed - Maximum iterations reached")
        
        # Log summary of hint usage (if any iterations with hints are still pending)
        if self._iterations_with_hint:
            logger.warning(
                f"⚠️  Note: {len(self._iterations_with_hint)} iterations were submitted with hints but haven't completed yet: "
                f"{sorted(self._iterations_with_hint.keys())}"
            )

        return self.database.get_best_program()

    def _submit_iteration(
        self, iteration: int, island_id: Optional[int] = None
    ) -> Optional[Future]:
        """Submit an iteration to the process pool, optionally pinned to a specific island"""
        try:
            # Use specified island or current island
            target_island = island_id if island_id is not None else self.database.current_island

            # Use thread-safe sampling that doesn't modify shared state
            # This fixes the race condition from GitHub issue #246
            parent, inspirations = self.database.sample_from_island(
                island_id=target_island,
                num_inspirations=self.config.prompt.num_top_programs
            )

            # Create database snapshot
            db_snapshot = self._create_database_snapshot()
            db_snapshot["sampling_island"] = target_island  # Mark which island this is for
            
            # Log if hint is in snapshot (for verification)
            if db_snapshot.get("coach_hint"):
                hint_gen_iter = db_snapshot.get("coach_hint_generated_at_iter")
                remaining_uses = self._hint_remaining_uses  # After decrement in snapshot creation
                # Track this iteration as one that received the hint (for accurate hint_used logging)
                # Store hint info so we can log it even if hint is cleared before iteration completes
                coach_hint = db_snapshot.get("coach_hint")
                hint_text = coach_hint.get("hint", "") if coach_hint else ""
                self._iterations_with_hint[iteration] = {
                    "hint_generated_at_iter": hint_gen_iter,
                    "hint": hint_text,
                }
                logger.info(
                    f"📤 Iteration {iteration} SUBMITTED with hint from iter {hint_gen_iter} "
                    f"(remaining uses: {remaining_uses}) - Will log 'hint_used' when iteration completes"
                )
                logger.debug(f"   💡 Hint preview: {hint_text[:80]}{'...' if len(hint_text) > 80 else ''}")

            # Submit to process pool
            future = self.executor.submit(
                _run_iteration_worker,
                iteration,
                db_snapshot,
                parent.id,
                [insp.id for insp in inspirations],
            )

            return future

        except Exception as e:
            logger.error(f"Error submitting iteration {iteration}: {e}")
            return None

    def _update_score_plot(self, iteration: Optional[int], child_program: "Program") -> None:
        """
        Append current iteration score to scores.csv and refresh score_plot.png (iters vs best score).
        Designed to be lightweight; silently no-op if matplotlib is unavailable.
        """
        # Try to get log_dir from config first
        log_dir = getattr(self.config, "log_dir", None)
        # If not set, try to infer from logging handlers
        if not log_dir:
            root_logger = logging.getLogger()
            for handler in root_logger.handlers:
                if isinstance(handler, logging.FileHandler):
                    log_file = handler.baseFilename
                    log_dir = os.path.dirname(log_file)
                    break
        # If still not found, try default location relative to current working directory
        if not log_dir:
            # Try to find openevolve_output/logs in current or parent directories
            cwd = os.getcwd()
            for base in [cwd, os.path.dirname(cwd)]:
                candidate = os.path.join(base, "openevolve_output", "logs")
                if os.path.isdir(candidate):
                    log_dir = candidate
                    break
        if not log_dir:
            return
        try:
            os.makedirs(log_dir, exist_ok=True)
        except Exception:
            return
        # Extract scores
        latest_score = None
        try:
            if isinstance(child_program.metrics, dict) and "combined_score" in child_program.metrics:
                latest_score = float(child_program.metrics["combined_score"])
        except Exception:
            latest_score = None
        if iteration is None or latest_score is None:
            return
        # CSV path
        csv_path = os.path.join(log_dir, "scores.csv")
        rows: List[Dict[str, Any]] = []
        # Load existing rows
        if os.path.isfile(csv_path):
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("iteration,"):
                            continue
                        parts = line.split(",")
                        if len(parts) >= 3:
                            try:
                                rows.append({
                                    "iteration": int(parts[0]),
                                    "latest_score": float(parts[1]),
                                    "best_score": float(parts[2]),
                                })
                            except Exception:
                                continue
            except Exception:
                rows = []
        # Compute best so far
        prev_best = max((r["best_score"] for r in rows), default=float("-inf"))
        best_score = max(prev_best, latest_score if latest_score is not None else float("-inf"))
        # Append current row
        rows.append({"iteration": int(iteration), "latest_score": latest_score, "best_score": best_score})
        # Rewrite CSV
        try:
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("iteration,latest_score,best_score\n")
                for r in rows:
                    f.write(f'{r["iteration"]},{r["latest_score"]},{r["best_score"]}\n')
        except Exception:
            pass
        # Try plotting (matplotlib optional)
        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend
            import matplotlib.pyplot as plt  # type: ignore
            import numpy as np  # type: ignore
        except Exception:
            return
        try:
            xs = np.array([r["iteration"] for r in rows], dtype=float)
            ys_best = np.array([r["best_score"] for r in rows], dtype=float)
            ys_latest = np.array([r["latest_score"] for r in rows], dtype=float)
            fig, ax = plt.subplots(figsize=(6, 3.5), dpi=150)
            # Scatter-only, clearly distinct dots for best vs latest
            ax.scatter(xs, ys_best, label="best_score", s=22, c="#1f77b4", edgecolors="#1f77b4", zorder=3)
            ax.scatter(xs, ys_latest, label="latest_score", s=18, facecolors="none", edgecolors="#ff7f0e", zorder=2)
            # Annotate simple slope over last window points (best curve)
            window = 10  # Simple default window for slope calculation
            if len(xs) >= window:
                xw = xs[-window:]
                yw = ys_best[-window:]
                try:
                    # linear fit slope
                    coeffs = np.polyfit(xw, yw, 1)
                    slope = coeffs[0]
                    ax.set_title(f"Score vs Iteration (best)  |  last-{window} slope: {slope:+.4f}", fontsize=9)
                except Exception:
                    ax.set_title("Score vs Iteration (best)", fontsize=9)
            else:
                ax.set_title("Score vs Iteration (best)", fontsize=9)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Combined Score")
            ax.grid(True, alpha=0.2, linestyle="--", linewidth=0.5)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            plot_path = os.path.join(log_dir, "score_plot.png")
            fig.savefig(plot_path)
            plt.close(fig)
        except Exception:
            # ignore plotting errors
            pass
