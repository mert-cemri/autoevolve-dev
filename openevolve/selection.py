"""
Selection strategies for multi-child generation

Determines which children to keep after generating multiple candidates
from a single parent.
"""

import logging
from typing import List, Optional

from openevolve.config import MultiChildConfig
from openevolve.iteration import Result
from openevolve.utils.code_analysis import ApproachSummary, calculate_diversity_score
from openevolve.utils.metrics_utils import get_fitness_score

logger = logging.getLogger(__name__)


def select_children(
    children_results: List[Result],
    approach_summaries: List[Optional[ApproachSummary]],
    config: MultiChildConfig,
) -> List[Result]:
    """
    Select which children to keep based on configured strategy

    Args:
        children_results: List of Result objects for generated children
        approach_summaries: List of ApproachSummary objects (or None for fallback)
        config: MultiChildConfig with selection strategy settings

    Returns:
        List of selected Result objects
    """
    if not children_results:
        return []

    strategy = config.selection_strategy.lower()

    if strategy == "auto":
        return select_auto(children_results, approach_summaries, config)
    elif strategy == "best":
        return select_best(children_results, config)
    elif strategy == "top_k":
        return select_top_k_diverse(children_results, approach_summaries, config)
    elif strategy == "pareto":
        return select_pareto(children_results, approach_summaries, config)
    else:
        logger.warning(f"Unknown selection strategy '{strategy}', using 'auto'")
        return select_auto(children_results, approach_summaries, config)


def select_auto(
    children_results: List[Result],
    approach_summaries: List[Optional[ApproachSummary]],
    config: MultiChildConfig,
) -> List[Result]:
    """
    Smart selection: auto-select small batches, diversity-check large batches

    For ≤auto_select_threshold children: Keep all passing min_score_threshold
    For >auto_select_threshold children: Use top-K diverse selection

    This is the default strategy optimized for the common case (3 children).
    """
    # Filter by minimum score threshold first
    valid = _filter_by_score(children_results, config.min_score_threshold)

    if not valid:
        logger.debug("No children passed min_score_threshold")
        return []

    # OPTIMIZATION: If ≤threshold children, assume diversity from prompting
    if len(children_results) <= config.auto_select_threshold:
        logger.debug(f"Auto-selecting all {len(valid)} children (≤{config.auto_select_threshold} total)")
        return valid

    # For >threshold children, use diversity-aware top-K selection
    logger.debug(f"Using top-K diverse selection ({len(children_results)} > {config.auto_select_threshold})")
    return select_top_k_diverse(children_results, approach_summaries, config)


def select_best(
    children_results: List[Result],
    config: MultiChildConfig,
) -> List[Result]:
    """
    Keep only the highest scoring child

    Conservative strategy for exploitation mode or limited database capacity.
    """
    if not children_results:
        return []

    # Find best by fitness score
    best = None
    best_fitness = float('-inf')

    for result in children_results:
        if result.child_program is None:
            continue

        fitness = get_fitness_score(result.child_metrics, [])

        if fitness >= config.min_score_threshold and fitness > best_fitness:
            best = result
            best_fitness = fitness

    if best is None:
        logger.debug("No children passed min_score_threshold")
        return []

    logger.debug(f"Selected best child with fitness {best_fitness:.4f}")
    return [best]


def select_top_k_diverse(
    children_results: List[Result],
    approach_summaries: List[Optional[ApproachSummary]],
    config: MultiChildConfig,
) -> List[Result]:
    """
    Keep top K children that meet score + diversity thresholds

    Greedy selection:
    1. Always keep best child
    2. Add next-best children if they're diverse from already-selected

    Args:
        children_results: List of Result objects
        approach_summaries: List of ApproachSummary (same order as results)
        config: Config with top_k, min_score_threshold, min_diversity_threshold

    Returns:
        List of selected Result objects (up to K)
    """
    # Filter by minimum score
    valid_results = []
    valid_summaries = []

    for i, result in enumerate(children_results):
        if result.child_program is None:
            continue

        fitness = get_fitness_score(result.child_metrics, [])

        if fitness >= config.min_score_threshold:
            valid_results.append(result)
            valid_summaries.append(approach_summaries[i] if i < len(approach_summaries) else None)

    if not valid_results:
        logger.debug("No children passed min_score_threshold")
        return []

    # Sort by fitness score (descending)
    sorted_indices = sorted(
        range(len(valid_results)),
        key=lambda i: get_fitness_score(valid_results[i].child_metrics, []),
        reverse=True
    )

    # Greedy selection with diversity constraint
    selected_indices = [sorted_indices[0]]  # Always keep best
    logger.debug(
        f"Selected child {sorted_indices[0]} (best, fitness: "
        f"{get_fitness_score(valid_results[sorted_indices[0]].child_metrics, []):.4f})"
    )

    for candidate_idx in sorted_indices[1:]:
        if len(selected_indices) >= config.top_k:
            break

        candidate_summary = valid_summaries[candidate_idx]

        # Check diversity from all already-selected children
        if candidate_summary is None:
            # No summary available, skip diversity check (conservative)
            logger.debug(f"Child {candidate_idx}: No summary, skipping diversity check")
            continue

        diverse_enough = True
        for selected_idx in selected_indices:
            selected_summary = valid_summaries[selected_idx]

            if selected_summary is None:
                # Can't check diversity without summaries
                continue

            diversity = calculate_diversity_score(candidate_summary, selected_summary)

            if diversity < config.min_diversity_threshold:
                diverse_enough = False
                logger.debug(
                    f"Child {candidate_idx} rejected: diversity {diversity:.2f} < "
                    f"{config.min_diversity_threshold} from child {selected_idx}"
                )
                break

        if diverse_enough:
            selected_indices.append(candidate_idx)
            fitness = get_fitness_score(valid_results[candidate_idx].child_metrics, [])
            logger.debug(f"Selected child {candidate_idx} (fitness: {fitness:.4f}, diverse)")

    selected_results = [valid_results[i] for i in selected_indices]
    logger.debug(f"Top-K selection: kept {len(selected_results)}/{len(valid_results)} children")

    return selected_results


def select_pareto(
    children_results: List[Result],
    approach_summaries: List[Optional[ApproachSummary]],
    config: MultiChildConfig,
) -> List[Result]:
    """
    Keep non-dominated children on Pareto frontier (score vs diversity trade-off)

    A child is non-dominated if no other child is better in both:
    - Fitness score
    - Average diversity from other children

    Args:
        children_results: List of Result objects
        approach_summaries: List of ApproachSummary (same order as results)
        config: Config with min_score_threshold

    Returns:
        List of non-dominated Result objects
    """
    # Filter by minimum score
    valid_results = []
    valid_summaries = []

    for i, result in enumerate(children_results):
        if result.child_program is None:
            continue

        fitness = get_fitness_score(result.child_metrics, [])

        if fitness >= config.min_score_threshold:
            valid_results.append(result)
            valid_summaries.append(approach_summaries[i] if i < len(approach_summaries) else None)

    if not valid_results:
        logger.debug("No children passed min_score_threshold")
        return []

    # Calculate fitness scores
    fitness_scores = [
        get_fitness_score(result.child_metrics, [])
        for result in valid_results
    ]

    # Calculate average diversity for each child
    avg_diversities = []
    for i in range(len(valid_results)):
        if valid_summaries[i] is None:
            avg_diversities.append(0.0)  # Conservative: low diversity if no summary
            continue

        diversities = []
        for j in range(len(valid_results)):
            if i == j or valid_summaries[j] is None:
                continue
            diversities.append(calculate_diversity_score(valid_summaries[i], valid_summaries[j]))

        avg_diversities.append(sum(diversities) / len(diversities) if diversities else 0.0)

    # Find Pareto frontier
    pareto_indices = []
    for i in range(len(valid_results)):
        dominated = False

        for j in range(len(valid_results)):
            if i == j:
                continue

            # Check if j dominates i (better in both dimensions)
            if (fitness_scores[j] >= fitness_scores[i] and
                avg_diversities[j] >= avg_diversities[i] and
                (fitness_scores[j] > fitness_scores[i] or avg_diversities[j] > avg_diversities[i])):
                dominated = True
                logger.debug(
                    f"Child {i} dominated by {j}: "
                    f"fitness ({fitness_scores[i]:.4f} vs {fitness_scores[j]:.4f}), "
                    f"diversity ({avg_diversities[i]:.4f} vs {avg_diversities[j]:.4f})"
                )
                break

        if not dominated:
            pareto_indices.append(i)
            logger.debug(
                f"Child {i} on Pareto frontier: "
                f"fitness {fitness_scores[i]:.4f}, diversity {avg_diversities[i]:.4f}"
            )

    pareto_results = [valid_results[i] for i in pareto_indices]
    logger.debug(f"Pareto selection: kept {len(pareto_results)}/{len(valid_results)} children")

    return pareto_results


def _filter_by_score(
    children_results: List[Result],
    min_score_threshold: float,
) -> List[Result]:
    """Filter children by minimum fitness score"""
    valid = []

    for result in children_results:
        if result.child_program is None:
            continue

        fitness = get_fitness_score(result.child_metrics, [])

        if fitness >= min_score_threshold:
            valid.append(result)

    return valid
