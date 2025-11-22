#!/usr/bin/env python3
"""
Final evaluation script for the graph coloring best program.
Tests the best evolved program against all test cases and provides detailed metrics.
"""

from evaluator import parse_graph_file, is_valid_coloring
import sys
import os
import importlib.util
import time
import json
from typing import Dict, List, Tuple
import glob

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_program(program_path: str):
    """Load the program from file"""
    spec = importlib.util.spec_from_file_location("program", program_path)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    return program


def evaluate_single_case(program, graph_data: Dict, timeout_seconds: int = 3000) -> Dict:
    """Evaluate program on a single test case with timeout"""
    result = {
        "name": graph_data["name"],
        "num_vertices": graph_data["num_vertices"],
        "num_edges": graph_data["num_edges"],
        "optimal_colors": graph_data.get("optimal_colors_used", None),
        "colors_used": None,
        "is_valid": False,
        "time_taken": None,
        "error": None,
        "optimality_ratio": None,
        "status": "failed",
    }

    try:
        start_time = time.time()

        # Run with basic timeout protection
        graph_coloring = program.color_graph(
            graph_data["num_vertices"], graph_data["num_edges"], graph_data["graph"]
        )

        end_time = time.time()
        time_taken = end_time - start_time

        # Check if timeout occurred (rough check)
        if time_taken > timeout_seconds:
            result["status"] = "timeout"
            result["time_taken"] = time_taken
            result["error"] = f"Execution took {time_taken:.1f}s (timeout: {timeout_seconds}s)"
            return result

        # Validate result format
        if not isinstance(graph_coloring, dict):
            result["error"] = f"Invalid return type: {type(graph_coloring)}"
            return result

        # Check coloring validity
        is_valid, error_message = is_valid_coloring(graph_coloring, graph_data["graph"])

        result["is_valid"] = is_valid
        result["time_taken"] = time_taken

        if is_valid:
            colors_used = len(set(graph_coloring.values()))
            result["colors_used"] = colors_used
            result["status"] = "success"

            # Calculate optimality ratio if we know the optimal
            if result["optimal_colors"] and colors_used > 0:
                result["optimality_ratio"] = result["optimal_colors"] / colors_used

        else:
            result["error"] = error_message
            result["status"] = "invalid"

    except Exception as e:
        result["error"] = str(e)
        result["status"] = "error"

    return result


def main():
    """Main evaluation function"""
    print("🎯 Final Evaluation of Best Graph Coloring Program")
    print("=" * 60)

    # Find the best program
    best_program_paths = [
        "openevolve_output/best/best_program.py",
        "openevolve_output/checkpoints/checkpoint_50/best_program.py",
    ]

    best_program_path = None
    for path in best_program_paths:
        if os.path.exists(path):
            best_program_path = path
            break

    if not best_program_path:
        # Try to find any checkpoint
        checkpoints = glob.glob("openevolve_output/checkpoints/checkpoint_*/best_program.py")
        if checkpoints:
            best_program_path = sorted(checkpoints)[-1]
            print(f"Using program from: {best_program_path}")
        else:
            print("❌ No best program found!")
            return

    # Load the program
    try:
        program = load_program(best_program_path)
        print(f"✅ Loaded program from: {best_program_path}")
    except Exception as e:
        print(f"❌ Failed to load program: {e}")
        return

    # Get all test cases
    test_cases_dir = "test_cases"
    test_files = glob.glob(os.path.join(test_cases_dir, "*.txt"))

    if not test_files:
        print(f"❌ No test files found in {test_cases_dir}")
        return

    print(f"📁 Found {len(test_files)} test cases")
    print()

    # Results storage
    all_results = []
    summary_stats = {
        "total_cases": len(test_files),
        "successful": 0,
        "invalid": 0,
        "errors": 0,
        "timeouts": 0,
        "total_time": 0.0,
        "optimality_ratios": [],
    }

    # Process each test case
    for i, test_file in enumerate(sorted(test_files), 1):
        filename = os.path.basename(test_file)
        print(f"[{i:2d}/{len(test_files)}] Testing {filename}...")

        # Parse graph data
        graph_data = parse_graph_file(test_file)
        if not graph_data:
            print(f"    ❌ Failed to parse {filename}")
            continue

        # Evaluate
        result = evaluate_single_case(program, graph_data, timeout_seconds=3000)
        all_results.append(result)

        # Update summary stats
        summary_stats["total_time"] += result.get("time_taken", 0) or 0

        if result["status"] == "success":
            summary_stats["successful"] += 1
            if result["optimality_ratio"]:
                summary_stats["optimality_ratios"].append(result["optimality_ratio"])
        elif result["status"] == "invalid":
            summary_stats["invalid"] += 1
        elif result["status"] == "timeout":
            summary_stats["timeouts"] += 1
        else:
            summary_stats["errors"] += 1

        # Print result
        status_emoji = {"success": "✅", "invalid": "❌", "error": "💥", "timeout": "⏰"}

        emoji = status_emoji.get(result["status"], "❓")

        if result["status"] == "success":
            opt_str = ""
            if result["optimality_ratio"]:
                opt_str = f" (ratio: {result['optimality_ratio']:.3f})"
            print(
                f"    {emoji} {result['colors_used']} colors in {result['time_taken']:.2f}s{opt_str}"
            )
        else:
            time_str = f" in {result['time_taken']:.2f}s" if result["time_taken"] else ""
            print(
                f"    {emoji} {result['status'].upper()}{time_str}: {result.get('error', 'Unknown error')}"
            )

    print()
    print("=" * 60)
    print("📊 SUMMARY RESULTS")
    print("=" * 60)

    # Print summary statistics
    print(f"Total test cases: {summary_stats['total_cases']}")
    print(
        f"Successful: {summary_stats['successful']} ({summary_stats['successful']/summary_stats['total_cases']*100:.1f}%)"
    )
    print(f"Invalid colorings: {summary_stats['invalid']}")
    print(f"Errors: {summary_stats['errors']}")
    print(f"Timeouts: {summary_stats['timeouts']}")
    print(f"Total time: {summary_stats['total_time']:.1f}s")
    print(f"Average time per case: {summary_stats['total_time']/summary_stats['total_cases']:.2f}s")

    if summary_stats["optimality_ratios"]:
        ratios = summary_stats["optimality_ratios"]
        print()
        print("🎯 OPTIMALITY ANALYSIS (for cases with known optimal):")
        print(f"Cases with known optimal: {len(ratios)}")
        print(f"Average optimality ratio: {sum(ratios)/len(ratios):.3f}")
        print(f"Best optimality ratio: {max(ratios):.3f}")
        print(f"Worst optimality ratio: {min(ratios):.3f}")

        # Count how many are close to optimal
        close_to_optimal = sum(1 for r in ratios if r >= 0.9)
        very_close = sum(1 for r in ratios if r >= 0.95)
        perfect = sum(1 for r in ratios if r >= 1.0)

        print(
            f"Within 10% of optimal: {close_to_optimal}/{len(ratios)} ({close_to_optimal/len(ratios)*100:.1f}%)"
        )
        print(
            f"Within 5% of optimal: {very_close}/{len(ratios)} ({very_close/len(ratios)*100:.1f}%)"
        )
        print(f"At or above optimal: {perfect}/{len(ratios)} ({perfect/len(ratios)*100:.1f}%)")

    print()
    print("=" * 60)
    print("📋 DETAILED RESULTS")
    print("=" * 60)

    # Sort results by status and optimality for better readability
    successful_results = [r for r in all_results if r["status"] == "success"]
    failed_results = [r for r in all_results if r["status"] != "success"]

    # Sort successful by optimality ratio (best first)
    successful_results.sort(key=lambda x: x.get("optimality_ratio", 0), reverse=True)

    print("✅ SUCCESSFUL CASES:")
    for result in successful_results:
        opt_str = ""
        if result["optimality_ratio"]:
            opt_str = f" | Ratio: {result['optimality_ratio']:.3f}"
        optimal_str = f" (opt: {result['optimal_colors']})" if result["optimal_colors"] else ""

        print(
            f"  {result['name']:<20} | {result['num_vertices']:4d}v {result['num_edges']:5d}e | "
            f"{result['colors_used']:3d} colors{optimal_str} | {result['time_taken']:.2f}s{opt_str}"
        )

    if failed_results:
        print()
        print("❌ FAILED CASES:")
        for result in failed_results:
            error_str = result.get("error", "Unknown error")[:50] + (
                "..." if len(result.get("error", "")) > 50 else ""
            )
            time_str = f" | {result['time_taken']:.2f}s" if result["time_taken"] else ""
            print(
                f"  {result['name']:<20} | {result['num_vertices']:4d}v {result['num_edges']:5d}e | "
                f"{result['status'].upper()}{time_str} | {error_str}"
            )

    # Save results to JSON
    output_file = "final_evaluation_results.json"
    results_data = {
        "program_path": best_program_path,
        "timestamp": time.time(),
        "summary": summary_stats,
        "detailed_results": all_results,
    }

    with open(output_file, "w") as f:
        json.dump(results_data, f, indent=2)

    print()
    print(f"💾 Detailed results saved to: {output_file}")


if __name__ == "__main__":
    main()
