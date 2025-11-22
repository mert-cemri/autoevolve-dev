"""
Simple controller for SysEvolve
"""

import asyncio
import logging
import os
import signal
import time
import uuid
from typing import Optional, Dict

from sysevolve.config import SimpleConfig
from sysevolve.database import Program, SimpleDatabase
from sysevolve.evaluator import SimpleEvaluator
from sysevolve.evolution.factory import create_evolution_method
from sysevolve.llm.ensemble import LLMEnsemble
from sysevolve.prompt.sampler import PromptSampler
from sysevolve.process_parallel import ProcessParallelController
from sysevolve.utils.format_utils import format_metrics_safe, format_improvement_safe
from sysevolve.utils.code_utils import extract_code_language, parse_full_rewrite, extract_diffs, apply_diff, format_diff_summary

logger = logging.getLogger(__name__)


class SysEvolve:
    """Simple evolutionary programming controller"""
    
    def __init__(self, initial_program_path: str, evaluation_file: str, config: SimpleConfig, output_dir: Optional[str] = None):
        self.config = config
        self.initial_program_path = initial_program_path
        self.evaluation_file = evaluation_file
        
        # Set up output directory
        self.output_dir = output_dir or config.output_dir or os.path.join(
            os.path.dirname(initial_program_path), "sysevolve_output"
        )
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set up logging
        self._setup_logging()
        
        # Load initial program
        with open(initial_program_path, 'r') as f:
            self.initial_program_code = f.read()
        
        # Extract language from code if not specified
        if not hasattr(config, 'language') or not config.language:
            config.language = extract_code_language(self.initial_program_code)
        
        # Initialize components
        self.llm_ensemble = LLMEnsemble(config.llm.models)
        self.prompt_sampler = PromptSampler(config=config)
        self.evaluator = SimpleEvaluator(evaluation_file, config=config)
        self.database = SimpleDatabase(config)
        
        # Initialize evolution method
        self.evolution_method = create_evolution_method(config.evolution_method, config)
        
        logger.info(f"Initialized SysEvolve with {initial_program_path} using evolution method: {self.evolution_method.get_method_name()}")

        # Initialize parallel processing components
        self.parallel_controller = None

        # TODO(accheng): add deterministic seeding?
    
    def _setup_logging(self) -> None:
        """Set up logging with file and console handlers"""
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        
        # Set up root logger
        root_logger = logging.getLogger()
        try:
            desired_level = getattr(logging, (self.config.log_level or "INFO").upper())
        except Exception:
            desired_level = logging.INFO
        root_logger.setLevel(desired_level)
        
        # Clear existing handlers to avoid duplicates
        root_logger.handlers.clear()
        
        # Add file handler
        log_file = os.path.join(log_dir, f"sysevolve_{time.strftime('%Y%m%d_%H%M%S')}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        file_handler.setLevel(desired_level)
        root_logger.addHandler(file_handler)
        
        # Add console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        console_handler.setLevel(desired_level)
        root_logger.addHandler(console_handler)
        
        logger.info(f"Logging to {log_file}")
    
    async def run(self, max_iterations: Optional[int] = None, checkpoint_path: Optional[str] = None) -> Optional[Program]:
        """Run the evolution process with checkpoint support"""
        max_iter = max_iterations or self.config.max_iterations
        
        # Determine starting iteration
        start_iteration = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            self._load_checkpoint(checkpoint_path)
            start_iteration = self.database.last_iteration + 1
            logger.info(f"Resuming from checkpoint at iteration {start_iteration}")
        else:
            start_iteration = self.database.last_iteration
        
        # Only add initial program if starting fresh (not resuming from checkpoint)
        should_add_initial = (
            start_iteration == 0
            and len(self.database.programs) == 0
            and not any(
                p.code == self.initial_program_code for p in self.database.programs.values()
            )
        )
        
        if should_add_initial:
            await self._add_initial_program()
        
        # Check if we should use parallel execution
        should_use_parallel = (
            self.config.enable_parallel and 
            self.config.parallel_evaluations > 1 and
            self.evolution_method.get_method_name() == "none"  # Only for none_evolution
        )
        
        # Debug logging for parallel execution decision
        logger.info(f"Parallel execution check:")
        logger.info(f"  enable_parallel: {self.config.enable_parallel}")
        logger.info(f"  parallel_evaluations: {self.config.parallel_evaluations}")
        logger.info(f"  evolution_method: {self.evolution_method.get_method_name()}")
        logger.info(f"  should_use_parallel: {should_use_parallel}")
        
        if should_use_parallel:
            logger.info(f"Using parallel execution with {self.config.parallel_evaluations} workers for none_evolution method")
            await self._run_parallel_evolution(start_iteration, max_iter)
        else:
            logger.info("Using sequential execution")
            await self._run_sequential_evolution(start_iteration, max_iter)
        
        # Save final checkpoint if needed
        final_iteration = start_iteration + max_iter
        if (self.config.enable_checkpoints and 
            final_iteration > 0 and 
            final_iteration % self.config.checkpoint_interval == 0):
            self._save_checkpoint(final_iteration)
        
        # Return best program
        best = self.database.get_best_program()
        if best:
            logger.info(f"Evolution complete. Best program score: {best.score:.4f}")
            self._save_best_program(best)
        
        return best
    
    async def _run_parallel_evolution(self, start_iteration: int, max_iter: int) -> None:
        """Run evolution using parallel processing"""
        try:
            self.parallel_controller = ProcessParallelController(
                self.config, self.evaluation_file, self.database
            )

            # Set up signal handlers for graceful shutdown
            def signal_handler(signum, frame):
                logger.info(f"Received signal {signum}, initiating graceful shutdown...")
                self.parallel_controller.request_shutdown()

                # Set up a secondary handler for immediate exit if user presses Ctrl+C again
                def force_exit_handler(signum, frame):
                    logger.info("Force exit requested - terminating immediately")
                    import sys
                    sys.exit(0)

                signal.signal(signal.SIGINT, force_exit_handler)

            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)

            self.parallel_controller.start()

            # Run evolution with parallel processing and checkpoint callback
            await self.parallel_controller.run_evolution(
                start_iteration, max_iter, checkpoint_callback=self._save_checkpoint
            )

        finally:
            # Clean up parallel processing resources
            if self.parallel_controller:
                self.parallel_controller.stop()
                self.parallel_controller = None

    async def _run_sequential_evolution(self, start_iteration: int, max_iter: int) -> None:
        """Run evolution using sequential processing"""
        # Evolution loop
        for iteration in range(start_iteration, start_iteration + max_iter):
            logger.info(f"Starting iteration {iteration + 1}/{start_iteration + max_iter}")
            
            # Sample a parent program
            parent = self.database.sample_program()
            if not parent:
                logger.warning("No parent program available")
                break
            
            # Generate new program
            iter_start_ts = time.time()
            generation_result = await self._generate_child_program(parent, iteration)
            if not generation_result:
                logger.warning("Failed to generate child program")
                continue
            
            child_code, prompt_dict, llm_response = generation_result
            
            # Evaluate child program
            # Debug: print full LLM response before evaluation
            try:
                logger.debug(
                    f"Full LLM response prior to evaluation (iteration {iteration + 1}):\n{llm_response if llm_response is not None else '<None>'}"
                )
            except Exception:
                # Ensure logging issues never block evaluation
                pass
            
            # Ensure child_code is clean (only for full rewrite mode)
            if not self.config.diff_based_evolution:
                try:
                    reparsed_code = parse_full_rewrite(child_code, self.config.language)
                    if reparsed_code:
                        child_code = reparsed_code
                except Exception:
                    # Parsing is best-effort; proceed with original child_code on failure
                    pass
            
            # Debug: print the exact child code that will be evaluated
            try:
                logger.debug(
                    f"Child code to evaluate (iteration {iteration + 1}, length {len(child_code) if child_code is not None else 0}):\n{child_code if child_code is not None else '<None>'}"
                )
            except Exception:
                pass
            child_id = str(uuid.uuid4())
            metrics = await self.evaluator.evaluate_program(child_code, child_id)
            elapsed_time = time.time() - iter_start_ts
            
            # Create child program
            child = Program(
                id=child_id,
                code=child_code,
                language=self.config.language,
                metrics=metrics,
                parent_id=parent.id,
                generation=parent.generation + 1,
                iteration_found=iteration + 1
            )
            
            # Add to database
            self.database.add(child)
            
            # Log prompt and response to database
            if self.config.log_prompts:
                self.database.log_prompt(
                    program_id=child.id,
                    template_key="evolution",
                    prompt=prompt_dict,
                    responses=[llm_response] if llm_response else []
                )
            
            # Update last iteration
            self.database.last_iteration = iteration + 1
            
            # Log progress in the same format as OpenEvolve
            logger.info(
                f"Iteration {iteration + 1}: Program {child.id} "
                f"(parent: {parent.id}) "
                f"completed in {elapsed_time:.2f}s"
            )
            
            # Log metrics separately if available
            if child.metrics:
                improvement_str = format_improvement_safe(parent.metrics, child.metrics)
                logger.info(
                    f"Metrics: {format_metrics_safe(child.metrics)} "
                    f"(Δ: {improvement_str})"
                )
            
            # Save checkpoint if enabled and at checkpoint interval
            if (self.config.enable_checkpoints and 
                iteration > 0 and 
                (iteration + 1) % self.config.checkpoint_interval == 0):
                self._save_checkpoint(iteration + 1)
            
            # Check if we should stop
            if not self.database.should_evolve():
                logger.info("Population size reached, stopping evolution")
                break
    
    async def _add_initial_program(self):
        """Add the initial program to the database"""
        logger.info("Evaluating initial program")
        
        initial_id = str(uuid.uuid4())
        metrics = await self.evaluator.evaluate_program(self.initial_program_code, initial_id)
        
        initial_program = Program(
            id=initial_id,
            code=self.initial_program_code,
            language=self.config.language,
            metrics=metrics,
            generation=0
        )
        
        self.database.add(initial_program)
        # Warn if combined_score is missing to mirror OpenEvolve UX
        if "combined_score" not in metrics:
            numeric_metrics = [
                v for v in metrics.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if numeric_metrics:
                avg_score = sum(numeric_metrics) / len(numeric_metrics)
                logger.warning(
                    f"⚠️  No 'combined_score' metric found in evaluation results. "
                    f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                    f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                    f"metric that properly weights different aspects of program performance."
                )
        logger.info(f"Initial program metrics: {format_metrics_safe(metrics)}")
    
    async def _generate_child_program(self, parent: Program, iteration: int) -> Optional[tuple[str, Dict[str, str], str]]:
        """Generate a child program from a parent
        
        Args:
            parent: Parent program to evolve from
            iteration: Current iteration number
            
        Returns:
            Tuple of (code, prompt_dict, response) or None if failed
        """
        try:
            # Get evolution context from the evolution method
            evolution_context = self.evolution_method.get_evolution_context(
                database=self.database,
                parent=parent,
                iteration=iteration
            )
            
            # Build prompt using prompt_sampler with evolution context
            prompt = self.prompt_sampler.build_evolution_prompt(
                current_program=parent.code,
                program_metrics=parent.metrics,
                language=self.config.language,
                evolution_context=evolution_context,
            )

            response = await self.llm_ensemble.generate_with_context(
                system_message=prompt["system"],
                messages=[{"role": "user", "content": prompt["user"]}]
            )
            
            # Parse the response based on evolution mode
            logger.debug(f"Raw LLM response: {repr(response)}")
            logger.debug(f"Response length: {len(response) if response else 0}")
            logger.debug(f"Response stripped length: {len(response.strip()) if response else 0}")
            
            if self.config.diff_based_evolution:
                # Parse diff-based response
                diff_blocks = extract_diffs(response)
                if not diff_blocks:
                    logger.warning(f"Iteration {iteration + 1}: No valid diffs found in response")
                    logger.warning(f"Raw response was: {repr(response)}")
                    return None
                
                # Apply the diffs to the parent code
                final_code = apply_diff(parent.code, response)
                changes_summary = format_diff_summary(diff_blocks)
                logger.debug(f"Applied diffs, changes: {changes_summary}")
            else:
                # Parse full rewrite response
                new_code = parse_full_rewrite(response, language=self.config.language)
                logger.debug(f"Parsed code: {repr(new_code)}")
                logger.debug(f"Parsed code length: {len(new_code) if new_code else 0}")
                
                if not new_code:
                    logger.warning(f"Iteration {iteration + 1}: No valid code found in response")
                    logger.warning(f"Raw response was: {repr(response)}")
                    return None
                
                final_code = new_code
            
            # Check code length
            if len(final_code) > self.config.max_code_length:
                logger.warning(f"Generated code exceeds maximum length ({len(final_code)} > {self.config.max_code_length}), skipping iteration")
                return None
            
            # Prepare prompt dictionary for logging
            prompt_dict = prompt
            
            return (final_code, prompt_dict, response)
                
        except Exception as e:
            logger.error(f"Failed to generate child program: {e}")
            return None
    
    def _save_checkpoint(self, iteration: int) -> None:
        """
        Save a checkpoint
        
        Args:
            iteration: Current iteration number
        """
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Create specific checkpoint directory
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)
        
        # Save the database
        self.database.save(checkpoint_path, iteration)
        
        # Save the best program found so far
        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
        
        if best_program:
            self._save_best_program(best_program, checkpoint_path)
        
        logger.info(f"Saved checkpoint at iteration {iteration} to {checkpoint_path}")
    
    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load a checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint directory
        """
        self.database.load(checkpoint_path)
        logger.info(f"Checkpoint loaded successfully (iteration {self.database.last_iteration})")
    
    def _save_best_program(self, program: Program, output_dir: Optional[str] = None):
        """Save the best program to file"""
        if output_dir is None:
            output_dir = os.path.join(self.output_dir, "best")
        else:
            output_dir = os.path.join(output_dir, "best")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save code
        code_path = os.path.join(output_dir, "best_program.py")
        with open(code_path, 'w') as f:
            f.write(program.code)
        
        # Save info as JSON
        info_path = os.path.join(output_dir, "best_program_info.json")
        import json
        with open(info_path, 'w') as f:
            json.dump({
                "id": program.id,
                "generation": program.generation,
                "iteration": program.iteration_found,
                "timestamp": program.timestamp,
                "parent_id": program.parent_id,
                "metrics": program.metrics,
                "score": program.score,
                "saved_at": time.time(),
            }, f, indent=2)
        
        logger.info(f"Saved best program to {code_path}")
