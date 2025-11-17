import asyncio
import os
import uuid
import logging
import time
from dataclasses import dataclass

from openevolve.database import Program, ProgramDatabase
from openevolve.config import Config
from openevolve.evaluator import Evaluator
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.prompt.sampler import PromptSampler
from openevolve.utils.code_utils import (
    apply_diff,
    extract_diffs,
    format_diff_summary,
    parse_full_rewrite,
)
from openevolve.utils.code_analysis import (
    summarize_approach_safe,
    ApproachSummary,
)
from openevolve.selection import select_children


@dataclass
class Result:
    """Resulting program and metrics from an iteration of OpenEvolve"""

    child_program: str = None
    parent: str = None
    child_metrics: str = None
    iteration_time: float = None
    prompt: str = None
    llm_response: str = None
    artifacts: dict = None


@dataclass
class MultiChildResult:
    """Resulting programs from multi-child generation"""

    children: list = None  # List of Result objects
    parent: str = None
    iteration_time: float = None


async def run_iteration_with_shared_db(
    iteration: int,
    config: Config,
    database: ProgramDatabase,
    evaluator: Evaluator,
    llm_ensemble: LLMEnsemble,
    prompt_sampler: PromptSampler,
):
    """
    Run a single iteration using shared memory database

    This is optimized for use with persistent worker processes.
    """
    logger = logging.getLogger(__name__)

    try:
        # Sample parent and inspirations from database
        parent, inspirations, sampling_mode = database.sample(num_inspirations=config.prompt.num_top_programs)

        # Get artifacts for the parent program if available
        parent_artifacts = database.get_artifacts(parent.id)

        # Get island-specific top programs for prompt context (maintain island isolation)
        parent_island = parent.metadata.get("island", database.current_island)
        island_top_programs = database.get_top_programs(5, island_idx=parent_island)
        island_previous_programs = database.get_top_programs(3, island_idx=parent_island)

        # Build prompt
        prompt = prompt_sampler.build_prompt(
            current_program=parent.code,
            parent_program=parent.code,
            program_metrics=parent.metrics,
            previous_programs=[p.to_dict() for p in island_previous_programs],
            top_programs=[p.to_dict() for p in island_top_programs],
            inspirations=[p.to_dict() for p in inspirations],
            language=config.language,
            evolution_round=iteration,
            diff_based_evolution=config.diff_based_evolution,
            program_artifacts=parent_artifacts if parent_artifacts else None,
            feature_dimensions=database.config.feature_dimensions,
            sampling_mode=sampling_mode,
        )

        result = Result(parent=parent)
        iteration_start = time.time()

        # Generate code modification
        llm_response = await llm_ensemble.generate_with_context(
            system_message=prompt["system"],
            messages=[{"role": "user", "content": prompt["user"]}],
        )

        # Parse the response
        if config.diff_based_evolution:
            diff_blocks = extract_diffs(llm_response)

            if not diff_blocks:
                logger.warning(f"Iteration {iteration+1}: No valid diffs found in response")
                return None

            # Apply the diffs
            child_code = apply_diff(parent.code, llm_response)
            changes_summary = format_diff_summary(diff_blocks)
        else:
            # Parse full rewrite
            new_code = parse_full_rewrite(llm_response, config.language)

            if not new_code:
                logger.warning(f"Iteration {iteration+1}: No valid code found in response")
                return None

            child_code = new_code
            changes_summary = "Full rewrite"

        # Check code length
        if len(child_code) > config.max_code_length:
            logger.warning(
                f"Iteration {iteration+1}: Generated code exceeds maximum length "
                f"({len(child_code)} > {config.max_code_length})"
            )
            return None

        # Evaluate the child program
        child_id = str(uuid.uuid4())
        result.child_metrics = await evaluator.evaluate_program(child_code, child_id)

        # Handle artifacts if they exist
        artifacts = evaluator.get_pending_artifacts(child_id)

        # Set template_key of Prompts
        template_key = (
            "full_rewrite_user" if not config.diff_based_evolution else "diff_user"
        )

        # Create a child program
        result.child_program = Program(
            id=child_id,
            code=child_code,
            language=config.language,
            parent_id=parent.id,
            generation=parent.generation + 1,
            metrics=result.child_metrics,
            iteration_found=iteration,
            metadata={
                "changes": changes_summary,
                "parent_metrics": parent.metrics,
            },
            prompts={
                template_key: {
                    "system": prompt["system"],
                    "user": prompt["user"],
                    "responses": [llm_response] if llm_response is not None else [],
                }
            } if database.config.log_prompts else None,
        )

        result.prompt = prompt
        result.llm_response = llm_response
        result.artifacts = artifacts
        result.iteration_time = time.time() - iteration_start
        result.iteration = iteration

        return result

    except Exception as e:
        logger.exception(f"Error in iteration {iteration}: {e}")
        return None


async def run_iteration_multi_child(
    iteration: int,
    config: Config,
    database: ProgramDatabase,
    evaluator: Evaluator,
    llm_ensemble: LLMEnsemble,
    prompt_sampler: PromptSampler,
):
    """
    Run a single iteration with multi-child generation

    Generates C diverse children from a single parent, each explicitly prompted
    to explore orthogonal optimization approaches.
    """
    logger = logging.getLogger(__name__)
    iteration_start = time.time()

    try:
        # Sample parent and inspirations from database
        parent, inspirations, sampling_mode = database.sample(num_inspirations=config.prompt.num_top_programs)

        # Determine number of children based on sampling mode
        if sampling_mode == "exploitation":
            num_children = config.multi_child.num_children_exploitation
        else:  # exploration or weighted
            num_children = config.multi_child.num_children_exploration

        logger.info(f"Iteration {iteration+1}: Generating {num_children} children (mode: {sampling_mode})")

        # Get parent artifacts and island context
        parent_artifacts = database.get_artifacts(parent.id)
        parent_island = parent.metadata.get("island", database.current_island)
        island_top_programs = database.get_top_programs(5, island_idx=parent_island)

        # Generate children sequentially with orthogonalization
        children_results = []
        previous_siblings = []  # Store previously generated children for diversity prompting
        approach_summaries = []  # Store approach summaries for diversity analysis

        for child_idx in range(num_children):
            logger.debug(f"Generating child {child_idx + 1}/{num_children}")

            # Build diversity-aware prompt
            prompt = prompt_sampler.build_prompt(
                current_program=parent.code,
                parent_program=parent.code,
                program_metrics=parent.metrics,
                previous_programs=[],  # Not used for multi-child
                top_programs=[p.to_dict() for p in island_top_programs],
                inspirations=[p.to_dict() for p in inspirations],
                language=config.language,
                evolution_round=iteration,
                diff_based_evolution=config.diff_based_evolution,
                program_artifacts=parent_artifacts if parent_artifacts else None,
                feature_dimensions=database.config.feature_dimensions,
                sampling_mode=sampling_mode,
                # Multi-child specific
                previous_siblings=previous_siblings,
                child_index=child_idx,
                num_children=num_children,
            )

            # Generate code modification
            llm_response = await llm_ensemble.generate_with_context(
                system_message=prompt["system"],
                messages=[{"role": "user", "content": prompt["user"]}],
            )

            # Parse the response
            if config.diff_based_evolution:
                diff_blocks = extract_diffs(llm_response)

                if not diff_blocks:
                    logger.warning(f"Child {child_idx + 1}: No valid diffs found in response")
                    continue

                child_code = apply_diff(parent.code, llm_response)
                changes_summary = format_diff_summary(diff_blocks)
            else:
                new_code = parse_full_rewrite(llm_response, config.language)

                if not new_code:
                    logger.warning(f"Child {child_idx + 1}: No valid code found in response")
                    continue

                child_code = new_code
                changes_summary = "Full rewrite"

            # Check code length
            if len(child_code) > config.max_code_length:
                logger.warning(
                    f"Child {child_idx + 1}: Generated code exceeds maximum length "
                    f"({len(child_code)} > {config.max_code_length})"
                )
                continue

            # Evaluate the child program
            child_id = str(uuid.uuid4())
            child_metrics = await evaluator.evaluate_program(child_code, child_id)

            # Handle artifacts
            artifacts = evaluator.get_pending_artifacts(child_id)

            # Set template_key
            template_key = (
                "full_rewrite_user" if not config.diff_based_evolution else "diff_user"
            )

            # Create child program
            child_program = Program(
                id=child_id,
                code=child_code,
                language=config.language,
                parent_id=parent.id,
                generation=parent.generation + 1,
                metrics=child_metrics,
                iteration_found=iteration,
                metadata={
                    "changes": changes_summary,
                    "parent_metrics": parent.metrics,
                    "child_index": child_idx,
                    "sampling_mode": sampling_mode,
                },
                prompts={
                    template_key: {
                        "system": prompt["system"],
                        "user": prompt["user"],
                        "responses": [llm_response] if llm_response is not None else [],
                    }
                } if database.config.log_prompts else None,
            )

            # Create result for this child
            result = Result(
                child_program=child_program,
                parent=parent,
                child_metrics=child_metrics,
                prompt=prompt,
                llm_response=llm_response,
                artifacts=artifacts,
            )

            children_results.append(result)

            # Summarize approach for next child's orthogonalization
            if config.multi_child.use_approach_summarization and child_idx < num_children - 1:
                # Only summarize if there will be more children (optimization)
                try:
                    summary = await summarize_approach_safe(child_code, llm_ensemble, config)
                    approach_summaries.append(summary)
                    logger.debug(f"Child {child_idx + 1} summary: {summary.strategy_description}")
                except Exception as e:
                    logger.warning(f"Failed to summarize child {child_idx + 1}: {e}")
                    # Fall back to code preview if summarization fails
                    summary = None
                    approach_summaries.append(None)
            else:
                summary = None
                approach_summaries.append(None)

            # Add to previous siblings for next child's prompt
            if config.multi_child.use_approach_summarization and summary is not None:
                # Use structured summary (Phase 2)
                previous_siblings.append({
                    "child_index": child_idx,
                    "summary": summary,
                })
            else:
                # Fall back to code preview (Phase 1)
                previous_siblings.append({
                    "code": child_code,
                    "child_index": child_idx,
                })

        # Select which children to keep based on strategy
        selected_children = select_children(
            children_results,
            approach_summaries,
            config.multi_child
        )

        logger.info(
            f"Iteration {iteration+1}: Generated {len(children_results)} children, "
            f"selected {len(selected_children)} using '{config.multi_child.selection_strategy}' strategy"
        )

        # Return multi-child result
        return MultiChildResult(
            children=selected_children,
            parent=parent,
            iteration_time=time.time() - iteration_start,
        )

    except Exception as e:
        logger.exception(f"Error in multi-child iteration {iteration}: {e}")
        return None
