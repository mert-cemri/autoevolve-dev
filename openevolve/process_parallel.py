"""
Process-based parallel controller for true parallelism
"""

import asyncio
import logging
import multiprocessing as mp
import pickle
import signal
import time
from concurrent.futures import ProcessPoolExecutor, Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.utils.metrics_utils import safe_numeric_average

logger = logging.getLogger(__name__)


def _should_retry_generation(artifacts: Optional[Dict[str, Any]], metrics: Dict[str, float]) -> bool:
    """
    Determine if generation should be retried based on evaluation result.
    
    Returns True if evaluation indicates an error occurred that can be fixed by regenerating.
    This is generalizable because:
    - Artifacts with stderr/traceback = exception occurred (code error)
    - Metrics with 'error' key = evaluation failed (code error)
    - These errors are generally retryable (syntax, import, runtime)
    
    Args:
        artifacts: Artifacts dictionary from evaluation (may be None)
        metrics: Metrics dictionary from evaluation (should be dict, but defensive check)
        
    Returns:
        True if generation should be retried, False otherwise
    """
    # Defensive check: ensure metrics is a dict
    if not isinstance(metrics, dict):
        return False
    
    # Check if metrics indicate an error
    # Evaluator returns {"error": 0.0} when evaluation fails
    has_error_metric = 'error' in metrics and metrics.get('error', 0.0) == 0.0
    
    # Check if artifacts contain error info from exception
    # Artifacts with stderr/traceback are only stored when exceptions occur
    has_exception_error = False
    if artifacts:
        has_exception_error = ('stderr' in artifacts or 'traceback' in artifacts)
    
    # Retry if either indicates an error (defensive check)
    return has_error_metric or has_exception_error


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


@dataclass
class MultiChildSerializableResult:
    """Result for multi-child generation that can be pickled"""

    children: List[Dict[str, Any]] = None  # List of child_program dicts
    parent_id: Optional[str] = None
    iteration_time: float = 0.0
    iteration: int = 0
    error: Optional[str] = None
    num_generated: int = 0  # Total generated
    num_selected: int = 0  # Number selected after filtering


def _worker_init(config_dict: dict, evaluation_file: str, parent_env: dict = None) -> None:
    """Initialize worker process with necessary components"""
    import os
    import logging
    
    # Set environment from parent process
    if parent_env:
        os.environ.update(parent_env)
    
    # Ensure logging is configured in worker process (inherits from parent but ensure it's set up)
    # Worker processes inherit logging config, but we ensure logger is available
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
        MultiChildConfig,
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

    # Create multi_child config if present
    multi_child_config = None
    if "multi_child" in config_dict and config_dict["multi_child"] is not None:
        multi_child_config = MultiChildConfig(**config_dict["multi_child"])

    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        database=database_config,
        evaluator=evaluator_config,
        multi_child=multi_child_config if multi_child_config else MultiChildConfig(),
        **{
            k: v
            for k, v in config_dict.items()
            if k not in ["llm", "prompt", "database", "evaluator", "multi_child"]
        },
    )
    
    # Log retry config values to verify they're set correctly
    # Use both print and logger to ensure visibility (worker processes may not inherit logging handlers)
    retry_msg = (
        f"Worker initialized with retry config: "
        f"max_generation_retries={_worker_config.max_generation_retries}, "
        f"max_evaluation_error_retries={_worker_config.max_evaluation_error_retries}"
    )
    print(f"[WORKER INIT] {retry_msg}")  # Print to ensure visibility
    logger.info(retry_msg)  # Also log for consistency
    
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
            max_line_changes=db_snapshot.get("max_line_changes"),
            sampling_mode=db_snapshot.get("sampling_mode"),
        )

        iteration_start = time.time()

        # Retry loop for evaluation errors (outer loop)
        max_eval_error_retries = getattr(_worker_config, 'max_evaluation_error_retries', 0)
        llm_response = None
        child_code = None
        changes_summary = None
        last_error = None
        eval_error_msg = None
        child_id = None
        child_metrics = None
        artifacts = None

        for eval_retry_attempt in range(max_eval_error_retries + 1):
            # Retry loop for generation failures (inner loop)
            max_gen_retries = getattr(_worker_config, 'max_generation_retries', 0)
            if eval_retry_attempt == 0:  # Log once per iteration
                logger.info(f"Single-child generation retry config: max_gen_retries={max_gen_retries} (from config.max_generation_retries={_worker_config.max_generation_retries})")
            llm_response = None
            child_code = None
            changes_summary = None
            last_error = None

            # Create copy of user message for retry attempts (don't modify original prompt)
            user_message = prompt["user"]
            if eval_retry_attempt > 0 and eval_error_msg:
                # Add evaluation error retry note
                eval_retry_note = f"""

{'='*80}
EVALUATION ERROR RETRY ATTEMPT {eval_retry_attempt + 1} of {max_eval_error_retries + 1}
{'='*80}

PREVIOUS EVALUATION FAILED: {eval_error_msg}

IMPORTANT: The previous generation was successful, but evaluation failed with an error.
Please fix the code to resolve this error. Common issues include:
- Syntax errors (missing colons, parentheses, etc.)
- Import errors (missing or incorrect imports)
- Missing functions or attributes
- Runtime errors (incorrect code logic)

Please review and fix the code carefully.
{'='*80}

"""
                user_message = prompt["user"] + eval_retry_note

            for gen_attempt in range(max_gen_retries + 1):
                # Create copy of user message for retry attempts (don't modify original prompt)
                gen_user_message = user_message  # Use outer loop's user_message (may include eval error note)
                if gen_attempt > 0:
                    # Add clear, visible retry note
                    retry_note = f"""

{'='*80}
GENERATION RETRY ATTEMPT {gen_attempt + 1} of {max_gen_retries + 1}
{'='*80}

PREVIOUS ATTEMPT FAILED: {last_error}

IMPORTANT: This is a retry attempt. The previous generation attempt failed due to a formatting or validation error.
Please ensure your response:
- Follows the EXACT format required ({'diff format' if _worker_config.diff_based_evolution else 'code block format'})
- Contains valid, parseable code
- Does not exceed the maximum code length limit
- Is complete and well-formed

Please be extra careful with formatting and ensure your response is correct.
{'='*80}

"""
                    gen_user_message = user_message + retry_note

                # Generate code modification (sync wrapper for async)
                try:
                    llm_response = asyncio.run(
                        _worker_llm_ensemble.generate_with_context(
                            system_message=prompt["system"],
                            messages=[{"role": "user", "content": gen_user_message}],
                        )
                    )
                except Exception as e:
                    last_error = f"LLM generation failed: {str(e)}"
                    logger.error(f"Generation attempt {gen_attempt + 1}: {last_error}")
                    if gen_attempt < max_gen_retries:
                        continue
                    return SerializableResult(error=last_error, iteration=iteration)

                # Check for None response
                if llm_response is None:
                    last_error = "LLM returned None response"
                    logger.warning(f"Generation attempt {gen_attempt + 1}: {last_error}")
                    if gen_attempt < max_gen_retries:
                        continue
                    return SerializableResult(error=last_error, iteration=iteration)

                # Parse response based on evolution mode
                if _worker_config.diff_based_evolution:
                    from openevolve.utils.code_utils import extract_diffs, apply_diff, format_diff_summary

                    diff_blocks = extract_diffs(llm_response)
                    if not diff_blocks:
                        last_error = "No valid diffs found in response"
                        logger.warning(f"Generation attempt {gen_attempt + 1}: {last_error}")
                        if gen_attempt < max_gen_retries:
                            continue
                        return SerializableResult(error=last_error, iteration=iteration)

                    child_code = apply_diff(parent.code, llm_response)
                    changes_summary = format_diff_summary(diff_blocks)
                else:
                    from openevolve.utils.code_utils import parse_full_rewrite

                    new_code = parse_full_rewrite(llm_response, _worker_config.language)
                    if not new_code:
                        last_error = "No valid code found in response"
                        logger.warning(f"Generation attempt {gen_attempt + 1}: {last_error}")
                        if gen_attempt < max_gen_retries:
                            continue
                        return SerializableResult(error=last_error, iteration=iteration)

                    child_code = new_code
                    changes_summary = "Full rewrite"

                # Check code length
                if len(child_code) > _worker_config.max_code_length:
                    last_error = f"Generated code exceeds maximum length ({len(child_code)} > {_worker_config.max_code_length})"
                    logger.warning(f"Generation attempt {gen_attempt + 1}: {last_error}")
                    if gen_attempt < max_gen_retries:
                        continue
                    return SerializableResult(error=last_error, iteration=iteration)

                # Success - break out of generation retry loop
                break

            # If all generation retries failed
            if child_code is None:
                error_msg = last_error if last_error else "Unknown generation error"
                return SerializableResult(
                    error=f"Generation failed after {max_gen_retries + 1} attempt(s): {error_msg}",
                    iteration=iteration,
                )

            # Evaluate the child program
            import uuid

            child_id = str(uuid.uuid4())
            
            try:
                child_metrics = asyncio.run(_worker_evaluator.evaluate_program(child_code, child_id))
            except Exception as e:
                logger.warning(f"Evaluation failed: {e}")
                # Set error metrics and break to retry or exit
                child_metrics = {"error": 0.0}
                artifacts = _worker_evaluator.get_pending_artifacts(child_id)
                # If retries available, continue to retry; otherwise break
                if eval_retry_attempt < max_eval_error_retries:
                    eval_error_msg = str(e)
                    logger.warning(
                        f"Evaluation attempt {eval_retry_attempt + 1} failed with exception, "
                        f"retrying generation: {eval_error_msg}"
                    )
                    continue  # Retry generation
                break  # No retries left, exit loop

            # Get artifacts
            artifacts = _worker_evaluator.get_pending_artifacts(child_id)

            # Check if we should retry generation based on evaluation error
            if _should_retry_generation(artifacts, child_metrics):
                if eval_retry_attempt < max_eval_error_retries:
                    # Extract error message from artifacts (defensive check for None)
                    eval_error_msg = ""
                    if artifacts:
                        eval_error_msg = artifacts.get('stderr', '')
                        if not eval_error_msg and 'traceback' in artifacts:
                            # Extract from traceback last line
                            tb_lines = [l.strip() for l in artifacts['traceback'].split('\n') if l.strip()]
                            if tb_lines:
                                eval_error_msg = tb_lines[-1]
                    if not eval_error_msg:
                        eval_error_msg = "Evaluation failed with exception"
                    
                    logger.warning(
                        f"Evaluation attempt {eval_retry_attempt + 1} failed with error, "
                        f"retrying generation: {eval_error_msg}"
                    )
                    continue  # Retry generation with error context
            
            # Success or non-retryable error - break out of evaluation retry loop
            break

        # Verify we have valid code and metrics (should always be true after loop, but defensive check)
        if child_code is None or child_metrics is None or child_id is None:
            error_msg = last_error if last_error else "Unknown error"
            return SerializableResult(
                error=f"Failed to generate valid code after {max_eval_error_retries + 1} evaluation retry attempt(s): {error_msg}",
                iteration=iteration,
            )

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
        )

    except Exception as e:
        logger.exception(f"Error in worker iteration {iteration}")
        return SerializableResult(error=str(e), iteration=iteration)


def _run_multi_child_iteration_worker(
    iteration: int, db_snapshot: Dict[str, Any], parent_id: str, inspiration_ids: List[str]
) -> MultiChildSerializableResult:
    """Run multi-child generation in a worker process"""
    try:
        _lazy_init_worker_components()

        iteration_start = time.time()

        # Reconstruct programs from snapshot
        programs = {pid: Program(**prog_dict) for pid, prog_dict in db_snapshot["programs"].items()}
        parent = programs[parent_id]
        inspirations = [programs[pid] for pid in inspiration_ids if pid in programs]

        # Get parent artifacts and island context
        parent_artifacts = db_snapshot["artifacts"].get(parent_id)
        parent_island = parent.metadata.get("island", db_snapshot["current_island"])
        island_programs = [
            programs[pid] for pid in db_snapshot["islands"][parent_island] if pid in programs
        ]
        island_programs.sort(
            key=lambda p: p.metrics.get("combined_score", safe_numeric_average(p.metrics)),
            reverse=True,
        )
        programs_for_prompt = island_programs[:_worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs]

        # Determine number of children based on sampling mode
        sampling_mode = db_snapshot.get("sampling_mode", "exploration")
        if sampling_mode == "exploitation":
            num_children = _worker_config.multi_child.num_children_exploitation
        else:
            num_children = _worker_config.multi_child.num_children_exploration

        logger.info(f"Worker iteration {iteration+1}: Generating {num_children} children (mode: {sampling_mode})")

        # Generate children sequentially with orthogonalization
        children_dicts = []
        previous_siblings = []

        for child_idx in range(num_children):
            logger.debug(f"Generating child {child_idx + 1}/{num_children}")

            # Build diversity-aware prompt
            prompt = _worker_prompt_sampler.build_prompt(
                current_program=parent.code,
                parent_program=parent.code,
                program_metrics=parent.metrics,
                previous_programs=[],
                top_programs=[p.to_dict() for p in programs_for_prompt],
                inspirations=[p.to_dict() for p in inspirations],
                language=_worker_config.language,
                evolution_round=iteration,
                diff_based_evolution=_worker_config.diff_based_evolution,
                program_artifacts=parent_artifacts,
                feature_dimensions=db_snapshot.get("feature_dimensions", []),
                max_line_changes=db_snapshot.get("max_line_changes"),
                sampling_mode=sampling_mode,
                # Multi-child specific
                previous_siblings=previous_siblings,
                child_index=child_idx,
                num_children=num_children,
            )

            # Retry loop for evaluation errors (outer loop, per child)
            max_eval_error_retries = getattr(_worker_config, 'max_evaluation_error_retries', 0)
            llm_response = None
            child_code = None
            changes_summary = None
            last_error = None
            eval_error_msg = None
            child_id = None
            child_metrics = None
            artifacts = None

            for eval_retry_attempt in range(max_eval_error_retries + 1):
                # Retry loop for generation failures (inner loop)
                max_gen_retries = getattr(_worker_config, 'max_generation_retries', 0)
                if eval_retry_attempt == 0:  # Log once per child
                    logger.info(f"Multi-child generation retry config (child {child_idx + 1}/{num_children}): max_gen_retries={max_gen_retries} (from config.max_generation_retries={_worker_config.max_generation_retries})")
                llm_response = None
                child_code = None
                changes_summary = None
                last_error = None

                # Create copy of user message for retry attempts (don't modify original prompt)
                user_message = prompt["user"]
                if eval_retry_attempt > 0 and eval_error_msg:
                    # Add evaluation error retry note
                    eval_retry_note = f"""

{'='*80}
EVALUATION ERROR RETRY ATTEMPT {eval_retry_attempt + 1} of {max_eval_error_retries + 1} (Child {child_idx + 1}/{num_children})
{'='*80}

PREVIOUS EVALUATION FAILED: {eval_error_msg}

IMPORTANT: The previous generation was successful, but evaluation failed with an error.
Please fix the code to resolve this error. Common issues include:
- Syntax errors (missing colons, parentheses, etc.)
- Import errors (missing or incorrect imports)
- Missing functions or attributes
- Runtime errors (incorrect code logic)

Please review and fix the code carefully.
{'='*80}

"""
                    user_message = prompt["user"] + eval_retry_note

                for gen_attempt in range(max_gen_retries + 1):
                    # Create copy of user message for retry attempts (don't modify original prompt)
                    gen_user_message = user_message  # Use outer loop's user_message (may include eval error note)
                    if gen_attempt > 0:
                        # Add clear, visible retry note
                        retry_note = f"""

{'='*80}
GENERATION RETRY ATTEMPT {gen_attempt + 1} of {max_gen_retries + 1} (Child {child_idx + 1}/{num_children})
{'='*80}

PREVIOUS ATTEMPT FAILED: {last_error}

IMPORTANT: This is a retry attempt. The previous generation attempt failed due to a formatting or validation error.
Please ensure your response:
- Follows the EXACT format required ({'diff format' if _worker_config.diff_based_evolution else 'code block format'})
- Contains valid, parseable code
- Does not exceed the maximum code length limit
- Is complete and well-formed

Please be extra careful with formatting and ensure your response is correct.
{'='*80}

"""
                        gen_user_message = user_message + retry_note

                    # Generate code modification
                    try:
                        llm_response = asyncio.run(
                            _worker_llm_ensemble.generate_with_context(
                                system_message=prompt["system"],
                                messages=[{"role": "user", "content": gen_user_message}],
                            )
                        )
                    except Exception as e:
                        last_error = f"LLM generation failed: {str(e)}"
                        logger.warning(f"Child {child_idx + 1}, generation attempt {gen_attempt + 1}: {last_error}")
                        if gen_attempt < max_gen_retries:
                            continue
                        # All retries exhausted for this child - skip to next child
                        break

                    if llm_response is None:
                        last_error = "LLM returned None response"
                        logger.warning(f"Child {child_idx + 1}, generation attempt {gen_attempt + 1}: {last_error}")
                        if gen_attempt < max_gen_retries:
                            continue
                        # All retries exhausted for this child - skip to next child
                        break

                    # Parse the response
                    if _worker_config.diff_based_evolution:
                        from openevolve.utils.code_utils import extract_diffs, apply_diff, format_diff_summary

                        diff_blocks = extract_diffs(llm_response)
                        if not diff_blocks:
                            last_error = "No valid diffs found in response"
                            logger.warning(f"Child {child_idx + 1}, generation attempt {gen_attempt + 1}: {last_error}")
                            if gen_attempt < max_gen_retries:
                                continue
                            # All retries exhausted for this child - skip to next child
                            break

                        child_code = apply_diff(parent.code, llm_response)
                        changes_summary = format_diff_summary(diff_blocks)
                    else:
                        from openevolve.utils.code_utils import parse_full_rewrite

                        new_code = parse_full_rewrite(llm_response, _worker_config.language)
                        if not new_code:
                            last_error = "No valid code found in response"
                            logger.warning(f"Child {child_idx + 1}, generation attempt {gen_attempt + 1}: {last_error}")
                            if gen_attempt < max_gen_retries:
                                continue
                            # All retries exhausted for this child - skip to next child
                            break

                        child_code = new_code
                        changes_summary = "Full rewrite"

                    # Check code length
                    if len(child_code) > _worker_config.max_code_length:
                        last_error = f"Generated code exceeds maximum length ({len(child_code)} > {_worker_config.max_code_length})"
                        logger.warning(f"Child {child_idx + 1}, generation attempt {gen_attempt + 1}: {last_error}")
                        if gen_attempt < max_gen_retries:
                            continue
                        # All retries exhausted for this child - skip to next child
                        break

                    # Success - break out of generation retry loop
                    break

                # If all generation retries failed for this child, skip to next child
                if child_code is None:
                    error_msg = last_error if last_error else "Unknown generation error"
                    logger.warning(f"Child {child_idx + 1}: Generation failed after {max_gen_retries + 1} attempt(s): {error_msg}")
                    break  # Break out of eval retry loop, then continue to next child

                # Evaluate the child program
                import uuid as uuid_module
                child_id = str(uuid_module.uuid4())

                try:
                    child_metrics = asyncio.run(_worker_evaluator.evaluate_program(child_code, child_id))
                except Exception as e:
                    logger.warning(f"Child {child_idx + 1} evaluation failed: {e}")
                    # Set error metrics and check if we should retry
                    child_metrics = {"error": 0.0}
                    artifacts = _worker_evaluator.get_pending_artifacts(child_id)
                    # If retries available, continue to retry; otherwise break
                    if eval_retry_attempt < max_eval_error_retries:
                        eval_error_msg = str(e)
                        logger.warning(
                            f"Child {child_idx + 1}, evaluation attempt {eval_retry_attempt + 1} failed with exception, "
                            f"retrying generation: {eval_error_msg}"
                        )
                        continue  # Retry generation
                    break  # No retries left, exit loop

                # Handle artifacts
                artifacts = _worker_evaluator.get_pending_artifacts(child_id)

                # Check if we should retry generation based on evaluation error
                if _should_retry_generation(artifacts, child_metrics):
                    if eval_retry_attempt < max_eval_error_retries:
                        # Extract error message from artifacts (defensive check for None)
                        eval_error_msg = ""
                        if artifacts:
                            eval_error_msg = artifacts.get('stderr', '')
                            if not eval_error_msg and 'traceback' in artifacts:
                                # Extract from traceback last line
                                tb_lines = [l.strip() for l in artifacts['traceback'].split('\n') if l.strip()]
                                if tb_lines:
                                    eval_error_msg = tb_lines[-1]
                        if not eval_error_msg:
                            eval_error_msg = "Evaluation failed with exception"
                        
                        logger.warning(
                            f"Child {child_idx + 1}, evaluation attempt {eval_retry_attempt + 1} failed with error, "
                            f"retrying generation: {eval_error_msg}"
                        )
                        continue  # Retry generation with error context
                
                # Success or non-retryable error - break out of evaluation retry loop
                break

            # If all retries failed for this child, skip to next child
            if child_code is None or child_metrics is None or child_id is None:
                continue

            # Set template_key
            template_key = "full_rewrite_user" if not _worker_config.diff_based_evolution else "diff_user"

            # Create child program dict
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
                    "child_index": child_idx,
                    "sampling_mode": sampling_mode,
                    "island": parent_island,
                },
                prompts={
                    template_key: {
                        "system": prompt["system"],
                        "user": prompt["user"],
                        "responses": [llm_response] if llm_response is not None else [],
                    }
                } if _worker_config.database.log_prompts else None,
            )

            children_dicts.append({
                "program": child_program.to_dict(),
                "artifacts": artifacts,
            })

            # Add to previous siblings for next child's prompt
            # Phase 1: Use code preview (Phase 2 summarization would go here)
            previous_siblings.append({
                "code": child_code,
                "child_index": child_idx,
            })

        # Apply selection strategy to filter children
        from openevolve.utils.metrics_utils import get_fitness_score

        num_generated = len(children_dicts)
        selected_children = []

        # Simple filter by min_score_threshold for now
        for child_dict in children_dicts:
            metrics = child_dict["program"]["metrics"]
            fitness = get_fitness_score(metrics, [])

            if fitness >= _worker_config.multi_child.min_score_threshold:
                selected_children.append(child_dict)

        num_selected = len(selected_children)
        iteration_time = time.time() - iteration_start

        logger.info(f"Worker iteration {iteration+1}: Generated {num_generated} children, selected {num_selected}")

        return MultiChildSerializableResult(
            children=selected_children,
            parent_id=parent.id,
            iteration_time=iteration_time,
            iteration=iteration,
            num_generated=num_generated,
            num_selected=num_selected,
        )

    except Exception as e:
        logger.exception(f"Error in multi-child worker iteration {iteration}")
        return MultiChildSerializableResult(error=str(e), iteration=iteration, children=[])


class ProcessParallelController:
    """Controller for process-based parallel evolution"""

    def __init__(self, config: Config, evaluation_file: str, database: ProgramDatabase, evolution_tracer=None, file_suffix: str = ".py", lr_scheduler=None):
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        self.evolution_tracer = evolution_tracer
        self.file_suffix = file_suffix
        self.lr_scheduler = lr_scheduler

        self.executor: Optional[ProcessPoolExecutor] = None
        self.shutdown_event = mp.Event()
        self.early_stopping_triggered = False

        # Number of worker processes
        self.num_workers = config.evaluator.parallel_evaluations
        self.num_islands = config.database.num_islands

        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")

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
            "max_generation_retries": config.max_generation_retries,
            "max_evaluation_error_retries": config.max_evaluation_error_retries,
            "language": config.language,
            "file_suffix": self.file_suffix,
            "multi_child": asdict(config.multi_child) if config.multi_child else None,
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

    def _create_database_snapshot(self, iteration: int = 0) -> Dict[str, Any]:
        """Create a serializable snapshot of the database state"""
        # Get current learning rate (max line changes)
        max_line_changes = None
        if self.lr_scheduler is not None:
            max_line_changes = self.lr_scheduler.get_lr(iteration)

        # Only include necessary data for workers
        snapshot = {
            "programs": {pid: prog.to_dict() for pid, prog in self.database.programs.items()},
            "islands": [list(island) for island in self.database.islands],
            "current_island": self.database.current_island,
            "feature_dimensions": self.database.config.feature_dimensions,
            "max_line_changes": max_line_changes,
            "artifacts": {},  # Will be populated selectively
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
                elif isinstance(result, MultiChildSerializableResult):
                    # Handle multi-child result
                    if not result.children:
                        logger.warning(f"Iteration {completed_iteration}: No children generated/selected")
                    else:
                        logger.info(
                            f"Iteration {completed_iteration}: {result.num_selected}/{result.num_generated} "
                            f"children selected from multi-child generation"
                        )

                        # Add each selected child to database
                        for child_dict in result.children:
                            child_program = Program(**child_dict["program"])

                            # Add to database
                            self.database.add(child_program, iteration=completed_iteration)

                            # Store artifacts
                            if child_dict.get("artifacts"):
                                self.database.store_artifacts(child_program.id, child_dict["artifacts"])

                            # Log evolution trace
                            if self.evolution_tracer:
                                parent_program = self.database.get(result.parent_id) if result.parent_id else None
                                if parent_program:
                                    island_id = child_program.metadata.get("island", self.database.current_island)

                                    # Get prompt from child program's prompts dict
                                    prompt = None
                                    llm_response = None
                                    if child_program.prompts:
                                        template_key = "full_rewrite_user" if not self.config.diff_based_evolution else "diff_user"
                                        prompt_data = child_program.prompts.get(template_key, {})
                                        prompt = {
                                            "system": prompt_data.get("system"),
                                            "user": prompt_data.get("user"),
                                        }
                                        responses = prompt_data.get("responses", [])
                                        llm_response = responses[0] if responses else None

                                    self.evolution_tracer.log_trace(
                                        iteration=completed_iteration,
                                        parent_program=parent_program,
                                        child_program=child_program,
                                        prompt=prompt,
                                        llm_response=llm_response,
                                        artifacts=child_dict.get("artifacts"),
                                        island_id=island_id,
                                        metadata={
                                            "iteration_time": result.iteration_time,
                                            "changes": child_program.metadata.get("changes", ""),
                                            "child_index": child_program.metadata.get("child_index", 0),
                                        }
                                    )

                            # Log child info
                            logger.info(
                                f"  Child {child_program.metadata.get('child_index', '?')}: "
                                f"Program {child_program.id} (parent: {result.parent_id})"
                            )

                            if child_program.metrics:
                                metrics_str = ", ".join(
                                    [
                                        f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                                        for k, v in child_program.metrics.items()
                                    ]
                                )
                                logger.info(f"    Metrics: {metrics_str}")

                        # Island management (only increment once per iteration, not per child)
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

                        # Check for new best among all children
                        best_child = self.database.get_best_program()
                        if best_child and best_child.iteration_found == completed_iteration:
                            logger.info(
                                f"🌟 New best solution found at iteration {completed_iteration}: "
                                f"{best_child.id}"
                            )

                        # Checkpoint callback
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

                        # Early stopping check (use best child's score)
                        if early_stopping_enabled and best_child and best_child.metrics:
                            current_score = None
                            if self.config.early_stopping_metric in best_child.metrics:
                                current_score = best_child.metrics[self.config.early_stopping_metric]
                            elif self.config.early_stopping_metric == "combined_score":
                                current_score = safe_numeric_average(best_child.metrics)
                            else:
                                logger.warning(
                                    f"Early stopping metric '{self.config.early_stopping_metric}' not found, using safe numeric average"
                                )
                                current_score = safe_numeric_average(best_child.metrics)

                            if current_score is not None:
                                if current_score > best_score + self.config.convergence_threshold:
                                    best_score = current_score
                                    iterations_without_improvement = 0
                                    logger.debug(
                                        f"Early stopping: New best score {best_score:.4f}, resetting patience counter"
                                    )
                                else:
                                    iterations_without_improvement += 1
                                    logger.debug(
                                        f"Early stopping: No improvement for {iterations_without_improvement}/{self.config.early_stopping_patience} iterations"
                                    )

                                if iterations_without_improvement >= self.config.early_stopping_patience:
                                    logger.info(
                                        f"Early stopping triggered: No improvement for {self.config.early_stopping_patience} iterations. "
                                        f"Best {self.config.early_stopping_metric}: {best_score:.4f}"
                                    )
                                    self.early_stopping_triggered = True
                                    break

                elif result.child_program_dict:
                    # Reconstruct program from dict
                    child_program = Program(**result.child_program_dict)

                    # Add to database (will auto-inherit parent's island)
                    # No need to specify target_island - database will handle parent island inheritance
                    self.database.add(child_program, iteration=completed_iteration)

                    # Store artifacts
                    if result.artifacts:
                        self.database.store_artifacts(child_program.id, result.artifacts)
                    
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

                    # Check for new best
                    if self.database.best_program_id == child_program.id:
                        logger.info(
                            f"🌟 New best solution found at iteration {completed_iteration}: "
                            f"{child_program.id}"
                        )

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
            parent, inspirations, sampling_mode = self.database.sample_from_island(
                island_id=target_island,
                num_inspirations=self.config.prompt.num_top_programs
            )

            # Create database snapshot with current iteration for LR scheduling
            db_snapshot = self._create_database_snapshot(iteration)
            db_snapshot["sampling_island"] = target_island  # Mark which island this is for
            db_snapshot["sampling_mode"] = sampling_mode  # Track exploration vs exploitation

            # Log LR if scheduler is active
            if db_snapshot.get("max_line_changes") is not None:
                logger.debug(f"Iteration {iteration}: max_line_changes={db_snapshot['max_line_changes']}")

            # Submit to process pool - route based on multi-child config
            if self.config.multi_child and self.config.multi_child.enabled:
                # Multi-child generation
                future = self.executor.submit(
                    _run_multi_child_iteration_worker,
                    iteration,
                    db_snapshot,
                    parent.id,
                    [insp.id for insp in inspirations],
                )
            else:
                # Single child generation (original behavior)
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
