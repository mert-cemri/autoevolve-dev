"""
Process-based parallel controller for SysEvolve
"""

import asyncio
import logging
import multiprocessing as mp
import pickle
import signal
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, Future
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sysevolve.config import Config
from sysevolve.database import Program, SimpleDatabase

logger = logging.getLogger(__name__)


@dataclass
class SerializableResult:
    """Result that can be pickled and sent between processes"""
    child_program_dict: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    iteration_time: float = 0.0
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    iteration: int = 0
    error: Optional[str] = None


def _worker_init(config_dict: dict, evaluation_file: str) -> None:
    """Initialize worker process with necessary components"""
    global _worker_config
    global _worker_evaluation_file
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler
    global _worker_evolution_method
    
    # Debug: Log environment variables in worker process
    import os
    logger.info(f"Worker: Environment variables - GEMINI_API_KEY: {bool(os.environ.get('GEMINI_API_KEY'))}, OPENAI_API_KEY: {bool(os.environ.get('OPENAI_API_KEY'))}")
    
    # Store config for later use
    # Reconstruct Config object from nested dictionaries
    from sysevolve.config import Config, LLMConfig, LLMModelConfig, PromptConfig
    
    # Reconstruct model objects
    models = [LLMModelConfig(**m) for m in config_dict['llm']['models']]
    evaluator_models = [LLMModelConfig(**m) for m in config_dict['llm']['evaluator_models']]
    
    # Create LLM config with models
    llm_dict = config_dict['llm'].copy()
    llm_dict['models'] = models
    llm_dict['evaluator_models'] = evaluator_models
    llm_config = LLMConfig(**llm_dict)
    
    # Ensure models inherit the shared configuration, but don't override individual model settings
    llm_config.update_model_params({
        'temperature': llm_config.temperature,
        'top_p': llm_config.top_p,
        'max_tokens': llm_config.max_tokens,
        'timeout': llm_config.timeout,
        'retries': llm_config.retries,
        'retry_delay': llm_config.retry_delay,
    }, overwrite=False)  # Don't override existing values
    
    # Only set API key if not already set in individual models
    # Don't override API base - individual models should keep their own API base
    for model in llm_config.models + llm_config.evaluator_models:
        if not model.api_key:
            model.api_key = llm_config.api_key
        # Don't override api_base - preserve individual model's API base
    
    # Create other configs
    prompt_config = PromptConfig(**config_dict['prompt'])
    
    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        **{k: v for k, v in config_dict.items() 
           if k not in ['llm', 'prompt']}
    )
    _worker_evaluation_file = evaluation_file
    
    # These will be lazily initialized on first use
    _worker_evaluator = None
    _worker_llm_ensemble = None  
    _worker_prompt_sampler = None
    _worker_evolution_method = None


def _lazy_init_worker_components():
    """Lazily initialize expensive components on first use"""
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler
    global _worker_evolution_method
    
    if _worker_llm_ensemble is None:
        from sysevolve.llm.ensemble import LLMEnsemble
        logger.info(f"Worker: Initializing LLM ensemble with models: {[m.name for m in _worker_config.llm.models]}")
        for model in _worker_config.llm.models:
            logger.info(f"Worker: Model {model.name} - API base: {model.api_base}, API key present: {bool(model.api_key)}")
            logger.info(f"Worker: Model {model.name} - API key value: {model.api_key[:10] if model.api_key else 'None'}...")
            logger.info(f"Worker: Model {model.name} - Full config: name={model.name}, api_base={model.api_base}, api_key={'***' if model.api_key else 'None'}")
        try:
            _worker_llm_ensemble = LLMEnsemble(_worker_config.llm.models)
            logger.info("Worker: LLM ensemble initialized successfully")
        except Exception as e:
            logger.error(f"Worker: Failed to initialize LLM ensemble: {e}")
            raise
    
    if _worker_prompt_sampler is None:
        from sysevolve.prompt.sampler import PromptSampler
        _worker_prompt_sampler = PromptSampler(config=_worker_config)
    
    if _worker_evaluator is None:
        from sysevolve.evaluator import SimpleEvaluator
        _worker_evaluator = SimpleEvaluator(_worker_evaluation_file, config=_worker_config)
    
    if _worker_evolution_method is None:
        from sysevolve.evolution.factory import create_evolution_method
        _worker_evolution_method = create_evolution_method(_worker_config.evolution_method, _worker_config)


def _run_iteration_worker(
    iteration: int,
    db_snapshot: Dict[str, Any],
    parent_id: str
) -> SerializableResult:
    """Run a single iteration in a worker process"""
    try:
        # Lazy initialization
        _lazy_init_worker_components()
        
        # Reconstruct programs from snapshot
        programs = {
            pid: Program(**prog_dict) 
            for pid, prog_dict in db_snapshot["programs"].items()
        }
        
        parent = programs[parent_id]
        
        # Get evolution context from the evolution method
        evolution_context = _worker_evolution_method.get_evolution_context(
            database=None,  # We don't need the full database in worker
            parent=parent,
            iteration=iteration
        )
        
        # Build prompt using prompt_sampler with evolution context
        prompt = _worker_prompt_sampler.build_evolution_prompt(
            current_program=parent.code,
            program_metrics=parent.metrics,
            language=_worker_config.language,
            evolution_context=evolution_context,
        )
        
        iteration_start = time.time()
        
        # Generate code modification (sync wrapper for async)
        llm_response = asyncio.run(
            _worker_llm_ensemble.generate_with_context(
                system_message=prompt["system"],
                messages=[{"role": "user", "content": prompt["user"]}],
            )
        )
        
        # Parse response based on evolution mode
        if _worker_config.diff_based_evolution:
            from sysevolve.utils.code_utils import extract_diffs, apply_diff, format_diff_summary
            
            diff_blocks = extract_diffs(llm_response)
            if not diff_blocks:
                return SerializableResult(
                    error=f"No valid diffs found in response",
                    iteration=iteration
                )
            
            child_code = apply_diff(parent.code, llm_response)
            changes_summary = format_diff_summary(diff_blocks)
        else:
            from sysevolve.utils.code_utils import parse_full_rewrite
            
            new_code = parse_full_rewrite(llm_response, _worker_config.language)
            if not new_code:
                return SerializableResult(
                    error=f"No valid code found in response",
                    iteration=iteration
                )
            
            child_code = new_code
            changes_summary = "Full rewrite"
        
        # Check code length
        if len(child_code) > _worker_config.max_code_length:
            return SerializableResult(
                error=f"Generated code exceeds maximum length ({len(child_code)} > {_worker_config.max_code_length})",
                iteration=iteration
            )
        
        # Evaluate the child program
        child_id = str(uuid.uuid4())
        child_metrics = asyncio.run(
            _worker_evaluator.evaluate_program(child_code, child_id)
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
        )
        
        iteration_time = time.time() - iteration_start
        
        return SerializableResult(
            child_program_dict=child_program.to_dict(),
            parent_id=parent.id,
            iteration_time=iteration_time,
            prompt=prompt,
            llm_response=llm_response,
            iteration=iteration
        )
        
    except Exception as e:
        logger.exception(f"Error in worker iteration {iteration}")
        return SerializableResult(
            error=str(e),
            iteration=iteration
        )


class ProcessParallelController:
    """Controller for process-based parallel evolution"""
    
    def __init__(self, config: Config, evaluation_file: str, database: SimpleDatabase):
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        
        self.executor: Optional[ProcessPoolExecutor] = None
        self.shutdown_event = mp.Event()
        
        # Number of worker processes
        self.num_workers = config.parallel_evaluations
        
        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")
    
    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled"""
        # Ensure API key is resolved from environment variables
        import os
        resolved_api_key = config.llm.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        
        # Update individual model configurations with resolved API key
        models_with_resolved_key = []
        for model in config.llm.models:
            model_dict = asdict(model)
            if not model_dict.get('api_key'):
                model_dict['api_key'] = resolved_api_key
            # Don't override individual model's API base - preserve it as-is
            models_with_resolved_key.append(model_dict)
        
        evaluator_models_with_resolved_key = []
        for model in config.llm.evaluator_models:
            model_dict = asdict(model)
            if not model_dict.get('api_key'):
                model_dict['api_key'] = resolved_api_key
            # Don't override individual model's API base - preserve it as-is
            evaluator_models_with_resolved_key.append(model_dict)
        
        # Manual serialization to handle nested objects properly
        return {
            'llm': {
                'models': models_with_resolved_key,
                'evaluator_models': evaluator_models_with_resolved_key,
                'api_base': config.llm.api_base,
                'api_key': resolved_api_key,
                'temperature': config.llm.temperature,
                'top_p': config.llm.top_p,
                'max_tokens': config.llm.max_tokens,
                'timeout': config.llm.timeout,
                'retries': config.llm.retries,
                'retry_delay': config.llm.retry_delay,
            },
            'prompt': asdict(config.prompt),
            'max_iterations': config.max_iterations,
            'checkpoint_interval': config.checkpoint_interval,
            'log_level': config.log_level,
            'log_dir': config.log_dir,
            'output_dir': config.output_dir,
            'language': config.language,
            'population_size': config.population_size,
            'max_code_length': config.max_code_length,
            'elite_ratio': config.elite_ratio,
            'evolution_method': config.evolution_method,
            'diff_based_evolution': config.diff_based_evolution,
            'timeout': config.timeout,
            'max_retries': config.max_retries,
            'parallel_evaluations': config.parallel_evaluations,
            'enable_parallel': config.enable_parallel,
            'cascade_evaluation': config.cascade_evaluation,
            'use_llm_feedback': config.use_llm_feedback,
            'llm_feedback_weight': config.llm_feedback_weight,
        }
    
    def start(self) -> None:
        """Start the process pool"""
        # Convert config to dict for pickling
        config_dict = self._serialize_config(self.config)
        
        # Create process pool with initializer
        self.executor = ProcessPoolExecutor(
            max_workers=self.num_workers,
            initializer=_worker_init,
            initargs=(config_dict, self.evaluation_file)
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
        snapshot = {
            "programs": {
                pid: prog.to_dict() 
                for pid, prog in self.database.programs.items()
            },
        }
        
        return snapshot
    
    async def run_evolution(
        self,
        start_iteration: int,
        max_iterations: int,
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
        
        # Track pending futures
        pending_futures: Dict[int, Future] = {}
        batch_size = min(self.num_workers * 2, max_iterations)
        
        # Submit initial batch
        for i in range(start_iteration, min(start_iteration + batch_size, total_iterations)):
            future = self._submit_iteration(i)
            if future:
                pending_futures[i] = future
        
        next_iteration = start_iteration + batch_size
        completed_iterations = 0
        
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
                result = future.result()
                
                if result.error:
                    logger.warning(f"Iteration {completed_iteration} error: {result.error}")
                elif result.child_program_dict:
                    # Reconstruct program from dict
                    child_program = Program(**result.child_program_dict)
                    
                    # Add to database
                    self.database.add(child_program)
                    
                    # Log prompts
                    if result.prompt and self.config.log_prompts:
                        self.database.log_prompt(
                            program_id=child_program.id,
                            template_key="evolution",
                            prompt=result.prompt,
                            responses=[result.llm_response] if result.llm_response else []
                        )
                    
                    # Update last iteration
                    self.database.last_iteration = completed_iteration + 1
                    
                    # Log progress
                    logger.info(
                        f"Iteration {completed_iteration + 1}: Program {child_program.id} "
                        f"(parent: {result.parent_id}) "
                        f"completed in {result.iteration_time:.2f}s"
                    )
                    
                    if child_program.metrics:
                        from sysevolve.utils.format_utils import format_metrics_safe
                        logger.info(f"Metrics: {format_metrics_safe(child_program.metrics)}")
                    
                    # Checkpoint callback
                    if completed_iteration > 0 and completed_iteration % self.config.checkpoint_interval == 0:
                        logger.info(f"Checkpoint interval reached at iteration {completed_iteration + 1}")
                        if checkpoint_callback:
                            checkpoint_callback(completed_iteration + 1)
                
            except Exception as e:
                logger.error(f"Error processing result from iteration {completed_iteration}: {e}")
            
            completed_iterations += 1
            
            # Submit next iteration
            if next_iteration < total_iterations and not self.shutdown_event.is_set():
                future = self._submit_iteration(next_iteration)
                if future:
                    pending_futures[next_iteration] = future
                    next_iteration += 1
        
        # Handle shutdown
        if self.shutdown_event.is_set():
            logger.info("Shutdown requested, canceling remaining evaluations...")
            for future in pending_futures.values():
                future.cancel()
        
        logger.info("Evolution completed")
        
        return self.database.get_best_program()
    
    def _submit_iteration(self, iteration: int) -> Optional[Future]:
        """Submit an iteration to the process pool"""
        try:
            # Sample parent
            parent = self.database.sample_program()
            if not parent:
                logger.warning(f"No parent program available for iteration {iteration}")
                return None
            
            # Create database snapshot
            db_snapshot = self._create_database_snapshot()
            
            # Submit to process pool
            future = self.executor.submit(
                _run_iteration_worker,
                iteration,
                db_snapshot,
                parent.id
            )
            
            return future
            
        except Exception as e:
            logger.error(f"Error submitting iteration {iteration}: {e}")
            return None
