"""
Simple evaluator for SysEvolve
"""

import asyncio
import importlib.util
import json
import logging
import os
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, Union, Optional

from sysevolve.utils.async_utils import run_sync_with_timeout
from sysevolve.evaluation_result import EvaluationResult
from sysevolve.prompt.sampler import PromptSampler

logger = logging.getLogger(__name__)


class SimpleEvaluator:
    """Simple program evaluator with cascade evaluation support"""
    
    def __init__(self, evaluation_file: str, config=None, llm_ensemble=None, database=None):
        self.evaluation_file = evaluation_file
        self.config = config
        self.llm_ensemble = llm_ensemble
        self.database = database
        self.evaluate_function = self._load_evaluation_function()
        
        # Initialize prompt sampler
        self.prompt_sampler = PromptSampler(config=config)
        
        # Pending artifacts storage for programs
        self._pending_artifacts: Dict[str, Dict[str, Union[str, bytes]]] = {}
        
    def _load_evaluation_function(self):
        """Load the evaluation function from file"""
        if not os.path.exists(self.evaluation_file):
            raise ValueError(f"Evaluation file {self.evaluation_file} not found")
        
        # Add the evaluation file's directory to Python path (for local imports)
        eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
            logger.debug(f"Added {eval_dir} to Python path for local imports")
        
        spec = importlib.util.spec_from_file_location("evaluation_module", self.evaluation_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load spec from {self.evaluation_file}")
        
        module = importlib.util.module_from_spec(spec)
        sys.modules["evaluation_module"] = module
        spec.loader.exec_module(module)
        
        if not hasattr(module, "evaluate"):
            raise AttributeError(f"Evaluation file {self.evaluation_file} does not contain an 'evaluate' function")
        
        self.evaluate_function = module.evaluate
        logger.info(f"Successfully loaded evaluation function from {self.evaluation_file}")
        
        # Validate cascade configuration if config is available
        if self.config:
            self._validate_cascade_configuration(module)
        
        return module.evaluate
    
    async def evaluate_program(self, code: str, program_id: str) -> Dict[str, Any]:
        """Evaluate a program and return metrics"""
        start_time = time.time()
        program_id_str = f" {program_id}" if program_id else ""
        
        # Check if artifacts are enabled
        artifacts_enabled = os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"
        
        # Retry logic for evaluation
        last_exception = None
        for attempt in range((self.config.max_retries if self.config else 3) + 1):
            # Create a temporary file with the code
            with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as temp_file:
                temp_file.write(code.encode("utf-8"))
                temp_file_path = temp_file.name
            
            try:
                # Run evaluation
                if self.config and self.config.cascade_evaluation:
                    # Run cascade evaluation
                    result = await self._cascade_evaluate(temp_file_path)
                else:
                    # Run direct evaluation
                    result = await self._direct_evaluate(temp_file_path)
                
                # Process the result based on type
                eval_result = self._process_evaluation_result(result)
                
                # Check if this was a timeout and capture artifacts if enabled
                if artifacts_enabled and program_id and eval_result.metrics.get("timeout") is True:
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}
                    
                    self._pending_artifacts[program_id].update(
                        {
                            "timeout": True,
                            "timeout_duration": self.config.timeout if self.config else 30,
                            "failure_stage": "evaluation",
                            "error_type": "timeout",
                        }
                    )
                
                # Add LLM feedback if configured
                llm_eval_result = None
                if self.config and hasattr(self.config, 'use_llm_feedback') and self.config.use_llm_feedback and self.llm_ensemble:
                    llm_result = await self._llm_evaluate(code, program_id=program_id)
                    llm_eval_result = self._process_evaluation_result(llm_result)
                    
                    # Combine metrics
                    llm_feedback_weight = getattr(self.config, 'llm_feedback_weight', 0.1)
                    for name, value in llm_result.metrics.items():
                        eval_result.metrics[f"llm_{name}"] = value * llm_feedback_weight
                
                # Store artifacts if enabled and present
                if (
                    artifacts_enabled
                    and (
                        eval_result.has_artifacts()
                        or (llm_eval_result and llm_eval_result.has_artifacts())
                    )
                    and program_id
                ):
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}
                    
                    # Merge eval_result artifacts with llm artifacts if they exist
                    if eval_result.has_artifacts():
                        self._pending_artifacts[program_id].update(eval_result.artifacts)
                        logger.debug(
                            f"Program{program_id_str} returned artifacts: "
                            f"{eval_result.artifacts}"
                        )
                    
                    if llm_eval_result and llm_eval_result.has_artifacts():
                        self._pending_artifacts[program_id].update(llm_eval_result.artifacts)
                        logger.debug(
                            f"Program{program_id_str} returned LLM artifacts: "
                            f"{llm_eval_result.artifacts}"
                        )
                
                elapsed = time.time() - start_time
                logger.info(
                    f"Evaluated program{program_id_str} in {elapsed:.2f}s: "
                    f"{eval_result.metrics}"
                )
                
                # Return just metrics for backward compatibility
                return eval_result.metrics
                
            except asyncio.TimeoutError:
                # Handle timeout specially - don't retry, just return timeout result
                timeout_duration = self.config.timeout if self.config else 30
                logger.warning(f"Evaluation timed out after {timeout_duration}s")
                
                # Capture timeout artifacts if enabled
                if artifacts_enabled and program_id:
                    self._pending_artifacts[program_id] = {
                        "timeout": True,
                        "timeout_duration": timeout_duration,
                        "failure_stage": "evaluation",
                        "error_type": "timeout",
                    }
                
                return {"error": 0.0, "timeout": True, "combined_score": 0.0}
                
            except Exception as e:
                last_exception = e
                logger.warning(
                    f"Evaluation attempt {attempt + 1}/{(self.config.max_retries if self.config else 3) + 1} failed for program{program_id_str}: {str(e)}"
                )
                traceback.print_exc()
                
                # Capture failure artifacts if enabled
                if artifacts_enabled and program_id:
                    self._pending_artifacts[program_id] = {
                        "stderr": str(e),
                        "traceback": traceback.format_exc(),
                        "failure_stage": "evaluation",
                        "attempt": attempt + 1,
                    }
                
                # If this is not the last attempt, wait a bit before retrying
                if attempt < (self.config.max_retries if self.config else 3):
                    await asyncio.sleep(1.0)  # Wait 1 second before retry
                
            finally:
                # Clean up temporary file
                if os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)
        
        # All retries failed
        logger.error(
            f"All evaluation attempts failed for program{program_id_str}. Last error: {str(last_exception)}"
        )
        return {"error": 0.0, "combined_score": 0.0}
    
    def _validate_cascade_configuration(self, module) -> None:
        """
        Validate cascade evaluation configuration and warn about potential issues

        Args:
            module: The loaded evaluation module
        """
        if self.config.cascade_evaluation:
            # Check if cascade functions exist
            has_stage1 = hasattr(module, "evaluate_stage1")
            has_stage2 = hasattr(module, "evaluate_stage2")

            if not has_stage1:
                logger.warning(
                    f"Configuration has 'cascade_evaluation: true' but evaluator "
                    f"'{self.evaluation_file}' does not define 'evaluate_stage1' function. "
                    f"This will fall back to direct evaluation, making the cascade setting useless. "
                    f"Consider setting 'cascade_evaluation: false' or implementing cascade functions."
                )
            elif not has_stage2:
                logger.warning(
                    f"Evaluator '{self.evaluation_file}' defines 'evaluate_stage1' but no additional "
                    f"cascade stage (evaluate_stage2). Consider implementing "
                    f"multi-stage evaluation for better cascade benefits."
                )
            else:
                logger.debug(
                    f"Cascade evaluation properly configured with available stage functions"
                )

    def _process_evaluation_result(self, result: Any) -> EvaluationResult:
        """
        Process evaluation result to handle both dict and EvaluationResult returns

        Args:
            result: Raw result from evaluation function

        Returns:
            EvaluationResult instance
        """
        if isinstance(result, dict):
            # Backward compatibility - wrap dict in EvaluationResult
            return EvaluationResult.from_dict(result)
        elif isinstance(result, EvaluationResult):
            # New format - use directly
            return result
        else:
            # Error case - return error metrics
            logger.warning(f"Unexpected evaluation result type: {type(result)}")
            return EvaluationResult(metrics={"error": 0.0, "combined_score": 0.0})

    def get_pending_artifacts(self, program_id: str) -> Union[Dict[str, Union[str, bytes]], None]:
        """
        Get and clear pending artifacts for a program

        Args:
            program_id: Program ID

        Returns:
            Artifacts dictionary or None if not found
        """
        return self._pending_artifacts.pop(program_id, None)

    async def _direct_evaluate(
        self, program_path: str
    ) -> Union[Dict[str, float], EvaluationResult]:
        """
        Directly evaluate a program using the evaluation function with timeout

        Args:
            program_path: Path to the program file

        Returns:
            Dictionary of metrics or EvaluationResult with metrics and artifacts

        Raises:
            asyncio.TimeoutError: If evaluation exceeds timeout
            Exception: If evaluation function raises an exception
        """
        timeout_duration = self.config.timeout if self.config else 30.0
        
        # Create a coroutine that runs the evaluation function in an executor
        async def run_evaluation():
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self.evaluate_function, program_path)

        # Run the evaluation with timeout - let exceptions bubble up for retry handling
        result = await asyncio.wait_for(run_evaluation(), timeout=timeout_duration)

        # Return result as-is to be processed by _process_evaluation_result
        return result

    async def _cascade_evaluate(
        self, program_path: str
    ) -> Union[Dict[str, float], EvaluationResult]:
        """
        Run cascade evaluation with increasingly challenging test cases

        Args:
            program_path: Path to the program file

        Returns:
            Dictionary of metrics or EvaluationResult with metrics and artifacts
        """
        # Import the evaluation module to get cascade functions if they exist
        try:
            # Add the evaluation file's directory to Python path so it can import local modules
            eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)
                logger.debug(f"Added {eval_dir} to Python path for cascade evaluation")

            spec = importlib.util.spec_from_file_location("evaluation_module", self.evaluation_file)
            if spec is None or spec.loader is None:
                return await self._direct_evaluate(program_path)

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Check if cascade functions exist
            if not hasattr(module, "evaluate_stage1"):
                return await self._direct_evaluate(program_path)

            timeout_duration = self.config.timeout if self.config else 30.0

            # Run first stage with timeout
            try:
                async def run_stage1():
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, module.evaluate_stage1, program_path)

                stage1_result = await asyncio.wait_for(run_stage1(), timeout=timeout_duration)
                stage1_eval_result = self._process_evaluation_result(stage1_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 1 evaluation timed out after {timeout_duration}s")
                return EvaluationResult(
                    metrics={"stage1_passed": 0.0, "error": 0.0, "timeout": True, "combined_score": 0.0},
                    artifacts={
                        "failure_stage": "stage1",
                        "timeout": True,
                    },
                )
            except Exception as e:
                logger.error(f"Error in stage 1 evaluation: {str(e)}")
                # Capture stage 1 failure with enhanced context
                error_context = self._create_cascade_error_context("stage1", e)
                return EvaluationResult(
                    metrics={"stage1_passed": 0.0, "error": 0.0, "combined_score": 0.0},
                    artifacts={
                        "stderr": str(e),
                        "traceback": traceback.format_exc(),
                        **error_context,
                    },
                )

            # Check if stage 1 has any errors - only proceed if no errors
            if stage1_eval_result.metrics.get("error", 0.0) > 0.0:
                return stage1_eval_result

            # Check if second stage exists
            if not hasattr(module, "evaluate_stage2"):
                return stage1_eval_result

            # Run second stage with timeout
            try:
                async def run_stage2():
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, module.evaluate_stage2, program_path)

                stage2_result = await asyncio.wait_for(run_stage2(), timeout=timeout_duration)
                stage2_eval_result = self._process_evaluation_result(stage2_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 2 evaluation timed out after {timeout_duration}s")
                # Capture stage 2 failure, but keep stage 1 results
                stage1_eval_result.artifacts.update(
                    {
                        "stage2_timeout": True,
                        "failure_stage": "stage2",
                    }
                )
                stage1_eval_result.metrics["stage2_passed"] = 0.0
                stage1_eval_result.metrics["timeout"] = True
                stage1_eval_result.metrics["combined_score"] = 0.0
                return stage1_eval_result
            except Exception as e:
                logger.error(f"Error in stage 2 evaluation: {str(e)}")
                # Capture stage 2 failure, but keep stage 1 results
                stage1_eval_result.artifacts.update(
                    {
                        "stage2_stderr": str(e),
                        "stage2_traceback": traceback.format_exc(),
                        "failure_stage": "stage2",
                    }
                )
                stage1_eval_result.metrics["stage2_passed"] = 0.0
                stage1_eval_result.metrics["combined_score"] = 0.0
                return stage1_eval_result

            # Merge results from stage 1 and 2
            merged_metrics = {}
            # Convert all values to float to avoid type errors
            for name, value in stage1_eval_result.metrics.items():
                if isinstance(value, (int, float)):
                    merged_metrics[name] = float(value)

            for name, value in stage2_eval_result.metrics.items():
                if isinstance(value, (int, float)):
                    merged_metrics[name] = float(value)

            # Merge artifacts
            merged_artifacts = {}
            merged_artifacts.update(stage1_eval_result.artifacts)
            merged_artifacts.update(stage2_eval_result.artifacts)

            merged_result = EvaluationResult(metrics=merged_metrics, artifacts=merged_artifacts)

            return merged_result

        except Exception as e:
            logger.error(f"Error in cascade evaluation: {str(e)}")
            # Return proper cascade failure result with enhanced context
            error_context = self._create_cascade_error_context("cascade_setup", e)
            return EvaluationResult(
                metrics={"stage1_passed": 0.0, "error": 0.0, "combined_score": 0.0},
                artifacts={
                    "stderr": str(e),
                    "traceback": traceback.format_exc(),
                    **error_context,
                },
            )

    def _create_cascade_error_context(self, stage: str, error: Exception) -> dict:
        """
        Create rich error context for cascade failures

        Args:
            stage: The stage where the error occurred
            error: The exception that was raised

        Returns:
            Dictionary with enhanced error context
        """
        import time

        return {
            "failure_stage": stage,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": time.time(),
            "cascade_config": self.config.cascade_evaluation if self.config else False,
            "timeout_config": self.config.timeout if self.config else 30,
            "evaluation_file": self.evaluation_file,
        }

    # def _passes_threshold(self, metrics: Dict[str, float], threshold: float) -> bool:
    #     """
    #     Check if metrics pass a threshold
        
    #     Uses 'combined_score' if available (for consistency with evolution),
    #     otherwise falls back to averaging all numeric metrics except 'error'

    #     Args:
    #         metrics: Dictionary of metric name to score
    #         threshold: Threshold to pass

    #     Returns:
    #         True if metrics pass threshold
    #     """
    #     if not metrics:
    #         return False

    #     # Use combined_score if available - this is what evolution uses
    #     if "combined_score" in metrics:
    #         score = metrics.get("combined_score")
    #         if isinstance(score, (int, float)):
    #             return float(score) >= threshold

    #     # Fallback: average all numeric metrics except 'error'
    #     # This maintains backward compatibility
    #     valid_metrics = []
    #     for name, value in metrics.items():
    #         # Skip 'error' keys and ensure values are numeric
    #         if name != "error" and isinstance(value, (int, float)):
    #             try:
    #                 valid_metrics.append(float(value))
    #             except (TypeError, ValueError):
    #                 logger.warning(f"Skipping non-numeric metric: {name}={value}")
    #                 continue

    #     if not valid_metrics:
    #         return False

    #     avg_score = sum(valid_metrics) / len(valid_metrics)
    #     return avg_score >= threshold

    # TODO(accheng): update how we handle LLM evaluation
    async def _llm_evaluate(self, program_code: str, program_id: str = "") -> EvaluationResult:
        """
        Use LLM to evaluate code quality

        Args:
            program_code: Code to evaluate
            program_id: Optional ID for logging

        Returns:
            EvaluationResult with metrics and artifacts
        """
        if not self.llm_ensemble:
            return EvaluationResult(metrics={})

        try:
            # Create evaluation prompt using template
            prompt = self.prompt_sampler.build_evaluation_prompt(program_code)
            system_message = prompt["system"]
            user_message = prompt["user"]

            # Get LLM response
            responses = await self.llm_ensemble.generate_all_with_context(
                system_message, [{"role": "user", "content": user_message}]
            )

            # Log prompt and response to database if available
            if self.database and program_id:
                self.database.log_prompt(
                    program_id=program_id,
                    template_key="evaluation",
                    prompt={"system": system_message, "user": user_message},
                    responses=responses,
                )

            # Extract JSON from response
            try:
                # Try to find JSON block
                json_pattern = r"```json\n(.*?)\n```"
                import re

                artifacts = {}
                avg_metrics = {}
                for i, response in enumerate(responses):
                    json_match = re.search(json_pattern, response, re.DOTALL)

                    if json_match:
                        json_str = json_match.group(1)
                    else:
                        # Try to extract JSON directly
                        json_str = response
                        # Remove non-JSON parts
                        start_idx = json_str.find("{")
                        end_idx = json_str.rfind("}") + 1
                        if start_idx >= 0 and end_idx > start_idx:
                            json_str = json_str[start_idx:end_idx]

                    # Parse JSON
                    result = json.loads(json_str)

                    # All non-numeric values are artifacts, all numeric values are metrics
                    metrics = {}
                    for key, value in result.items():
                        if not isinstance(value, (int, float)):
                            artifacts[key] = value
                        else:
                            metrics[key] = float(value)

                    # Weight of the model in the ensemble
                    weight = self.llm_ensemble.weights[i] if self.llm_ensemble.weights else 1.0

                    # Average the metrics
                    for name, value in metrics.items():
                        if name in avg_metrics:
                            avg_metrics[name] += value * weight
                        else:
                            avg_metrics[name] = value * weight

                return EvaluationResult(
                    metrics=avg_metrics,
                    artifacts=artifacts,
                )

            except Exception as e:
                logger.warning(f"Error parsing LLM response: {str(e)}")
                return EvaluationResult(metrics={})

        except Exception as e:
            logger.error(f"Error in LLM evaluation: {str(e)}")
            traceback.print_exc()
            return EvaluationResult(metrics={})
