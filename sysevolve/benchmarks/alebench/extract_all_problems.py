#!/usr/bin/env python3
"""
Extract all ALE-Bench problems to organized directory structure.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Any
import datetime
import ale_bench
from ale_bench.data import load_problem

def extract_problem_data(problem_id: str, output_dir: Path) -> Dict[str, Any]:
    """Extract a single problem's data and save to directory."""
    print(f"Extracting {problem_id}...")

    try:
        # Load problem data
        result = load_problem(problem_id, lite_version=True)
        problem, seeds, standings, rank_perf_map, temp_dir = result

        # Create problem directory
        prob_dir = output_dir / problem_id
        prob_dir.mkdir(exist_ok=True)

        # Extract metadata
        metadata = {
            'problem_id': problem_id,
            'problem_type': problem.metadata.problem_type.value,
            'score_type': problem.metadata.score_type.value,
            'contest_date': problem.metadata.start_at.isoformat(),
            'time_limit': problem.constraints.time_limit,
            'memory_limit': problem.constraints.memory_limit,
            'statement_length': len(problem.statement),
            'num_images': len(problem.statement_images),
            'public_test_cases': len(seeds.public),
            'private_test_cases': len(seeds.private),
            'participants': len(standings.standings_scores),
        }

        # Add contest statistics if available
        if standings.standings_scores:
            scores = [score for _, score in standings.standings_scores]
            metadata.update({
                'winning_score': scores[0],
                'median_score': scores[len(scores) // 2],
                'last_score': scores[-1],
                'score_range': abs(scores[0] - scores[-1])
            })

        # Save metadata
        with open(prob_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        # Save problem statement
        with open(prob_dir / 'statement.md', 'w') as f:
            f.write(problem.statement)

        # Save images if any
        if problem.statement_images:
            images_dir = prob_dir / 'images'
            images_dir.mkdir(exist_ok=True)
            for i, img in enumerate(problem.statement_images):
                # Handle both PIL images and strings
                if hasattr(img, 'save'):
                    img.save(images_dir / f'image_{i+1}.png')
                else:
                    # If it's a string (path or base64), save as text reference
                    with open(images_dir / f'image_{i+1}_ref.txt', 'w') as f:
                        f.write(str(img))

        # Save test case info
        test_info = {
            'public_seeds': seeds.public,
            'private_seeds': seeds.private[:10],  # First 10 private seeds only
            'total_private': len(seeds.private)
        }
        with open(prob_dir / 'test_cases.json', 'w') as f:
            json.dump(test_info, f, indent=2)

        # Save standings (top 50 only to save space)
        standings_data = {
            'total_participants': len(standings.standings_scores),
            'top_50_standings': standings.standings_scores[:50],
            'bottom_10_standings': standings.standings_scores[-10:] if len(standings.standings_scores) > 50 else []
        }
        with open(prob_dir / 'standings.json', 'w') as f:
            json.dump(standings_data, f, indent=2)

        print(f"✅ {problem_id} extracted successfully")
        return metadata

    except Exception as e:
        error_msg = f"❌ Error extracting {problem_id}: {e}"
        print(error_msg)
        return {'problem_id': problem_id, 'error': str(e)}

def main():
    # Setup directories
    base_dir = Path('/Users/oliver/Code/sysevolve/benchmarks/alebench/problems')
    base_dir.mkdir(exist_ok=True)

    # Get all problem IDs
    all_problems = ale_bench.list_problem_ids(lite_version=False)
    print(f"Found {len(all_problems)} problems to extract")

    # Extract each problem
    extraction_summary = []
    successful_extractions = 0
    failed_extractions = 0

    for i, problem_id in enumerate(all_problems, 1):
        print(f"\n[{i}/{len(all_problems)}] Processing {problem_id}")

        try:
            metadata = extract_problem_data(problem_id, base_dir)
            extraction_summary.append(metadata)

            if 'error' not in metadata:
                successful_extractions += 1
            else:
                failed_extractions += 1

        except KeyboardInterrupt:
            print("\nExtraction interrupted by user")
            break
        except Exception as e:
            print(f"❌ Unexpected error with {problem_id}: {e}")
            extraction_summary.append({'problem_id': problem_id, 'error': str(e)})
            failed_extractions += 1

    # Save extraction summary
    summary = {
        'extraction_date': datetime.datetime.now().isoformat(),
        'total_problems': len(all_problems),
        'successful_extractions': successful_extractions,
        'failed_extractions': failed_extractions,
        'problems': extraction_summary
    }

    with open(base_dir / 'extraction_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n" + "="*60)
    print(f"EXTRACTION COMPLETE")
    print(f"Total problems: {len(all_problems)}")
    print(f"Successful: {successful_extractions}")
    print(f"Failed: {failed_extractions}")
    print(f"Summary saved to: {base_dir / 'extraction_summary.json'}")
    print(f"="*60)

if __name__ == "__main__":
    main()