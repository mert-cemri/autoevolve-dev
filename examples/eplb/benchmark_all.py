#!/usr/bin/env python3
"""
Benchmark script to evaluate all EPLB programs multiple times and generate statistics.
"""

import sys
import os
import statistics
from pathlib import Path
from typing import List, Dict, Tuple
from evaluator import evaluate

# Add current directory to path
_current_dir = Path(__file__).parent
sys.path.insert(0, str(_current_dir))

# Configuration
NUM_RUNS = 3
EPLB_DIR = _current_dir.parent.parent / "eplb"


def find_all_programs() -> List[Path]:
    """Find all program files to test."""
    programs = []
    
    # Add initial program
    initial_program = _current_dir / "initial_program.py"
    if initial_program.exists():
        programs.append(initial_program)
    
    # Add all evolved programs from eplb directory
    if EPLB_DIR.exists():
        for program_file in sorted(EPLB_DIR.glob("*.py")):
            programs.append(program_file)
    
    return programs


def run_evaluation(program_path: Path, run_num: int) -> float:
    """Run a single evaluation and return the combined score."""
    print(f"  Run {run_num}/{NUM_RUNS}...", end=" ", flush=True)
    try:
        result = evaluate(str(program_path))
        score = result.get("combined_score", 0.0)
        print(f"✓ Score: {score:.6f}")
        return score
    except Exception as e:
        print(f"✗ Error: {str(e)[:50]}")
        return 0.0


def benchmark_program(program_path: Path) -> Tuple[str, List[float], float, float]:
    """Benchmark a single program multiple times."""
    program_name = program_path.name
    print(f"\n{'='*70}")
    print(f"Testing: {program_name}")
    print(f"{'='*70}")
    
    scores = []
    for run in range(1, NUM_RUNS + 1):
        score = run_evaluation(program_path, run)
        scores.append(score)
    
    # Calculate statistics
    avg_score = statistics.mean(scores) if scores else 0.0
    std_score = statistics.stdev(scores) if len(scores) > 1 else 0.0
    
    return program_name, scores, avg_score, std_score


def format_table(results: List[Tuple[str, List[float], float, float]]) -> str:
    """Format results as a clean table."""
    # Table header
    header = f"{'Program Name':<40} {'Run 1':>12} {'Run 2':>12} {'Run 3':>12} {'Average':>12} {'Std Dev':>12}"
    separator = "-" * 100
    
    lines = [separator, header, separator]
    
    # Table rows
    for program_name, scores, avg, std in results:
        run1 = f"{scores[0]:.6f}" if len(scores) > 0 else "N/A"
        run2 = f"{scores[1]:.6f}" if len(scores) > 1 else "N/A"
        run3 = f"{scores[2]:.6f}" if len(scores) > 2 else "N/A"
        avg_str = f"{avg:.6f}"
        std_str = f"{std:.6f}"
        
        row = f"{program_name:<40} {run1:>12} {run2:>12} {run3:>12} {avg_str:>12} {std_str:>12}"
        lines.append(row)
    
    lines.append(separator)
    return "\n".join(lines)


def main():
    """Main execution function."""
    print("="*70)
    print("EPLB Benchmark Suite")
    print("="*70)
    print(f"Running each program {NUM_RUNS} times...")
    print(f"EPLB directory: {EPLB_DIR}")
    print()
    
    # Find all programs
    programs = find_all_programs()
    
    if not programs:
        print("ERROR: No programs found to test!")
        return 1
    
    print(f"Found {len(programs)} program(s) to test\n")
    
    # Benchmark all programs
    results = []
    for program_path in programs:
        try:
            result = benchmark_program(program_path)
            results.append(result)
        except Exception as e:
            print(f"ERROR testing {program_path.name}: {e}")
            continue
    
    # Print results table
    table_output = format_table(results)
    print("\n" + "="*70)
    print("BENCHMARK RESULTS")
    print("="*70)
    print(table_output)
    
    # Find best program
    summary_lines = []
    if results:
        best_program = max(results, key=lambda x: x[2])  # Sort by average
        summary = f"\n🏆 Best Program: {best_program[0]}\n   Average Score: {best_program[2]:.6f}\n   Std Deviation:  {best_program[3]:.6f}"
        print(summary)
        summary_lines.append(summary)
    
    # Save results to file
    output_file = _current_dir / "benchmark_results.txt"
    with open(output_file, "w") as f:
        f.write("="*70 + "\n")
        f.write("EPLB BENCHMARK RESULTS\n")
        f.write("="*70 + "\n")
        f.write(f"Generated: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of runs per program: {NUM_RUNS}\n")
        f.write(f"Total programs tested: {len(results)}\n")
        f.write("\n")
        f.write(table_output)
        f.write("\n")
        f.write("\n".join(summary_lines))
        f.write("\n")
    
    print(f"\n✅ Results saved to: {output_file}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

