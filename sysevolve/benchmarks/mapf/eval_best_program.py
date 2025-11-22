#!/usr/bin/env python3
"""
Evaluate the best MAPF program from OpenEvolve output
"""

from evaluator import parse_scenario_file, parse_map_file, is_valid_solution
import sys
import os
import importlib.util
import time
import json
import glob
from typing import Dict, List
from collections import defaultdict


def load_program(program_path: str):
    """Load the program from file"""
    spec = importlib.util.spec_from_file_location("program", program_path)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    return program


def get_all_test_scenarios():
    """
    Get ALL test scenarios (not the limited subset used during evolution)
    """
    test_cases_dir = os.path.join(os.path.dirname(__file__), "test_cases")
    scen_dir = os.path.join(test_cases_dir, "scen-random")
    map_dir = os.path.join(test_cases_dir, "mapf-map")

    # Get all scenario files
    scen_files = glob.glob(os.path.join(scen_dir, "*.scen"))
    scen_files = sorted(scen_files)

    # Group scenarios by map name
    scenarios_by_map = defaultdict(list)
    for scen_file in scen_files:
        basename = os.path.basename(scen_file)
        map_name = (
            basename.rsplit("-random-", 1)[0]
            if "-random-" in basename
            else basename.rsplit(".", 1)[0]
        )
        scenarios_by_map[map_name].append(scen_file)

    # Select up to 2 scenarios per map (same as evaluator for consistency)
    selected_scenarios = []
    for map_name, map_scen_files in sorted(scenarios_by_map.items()):
        for scen_file in map_scen_files[:2]:
            scenario_data = parse_scenario_file(scen_file, map_dir)
            if scenario_data:
                selected_scenarios.append(scenario_data)

    return selected_scenarios


def evaluate_scenario(program, scenario: Dict, max_agents: int = 20) -> Dict:
    """Evaluate program on a single MAPF scenario"""
    scen_name = scenario["scen_name"]
    map_data = scenario["map"]
    all_agents = scenario["agents"]

    # Limit agents for evaluation (same as in evaluator)
    agents = all_agents[:max_agents]

    result = {
        "scenario": scen_name,
        "map_width": map_data["width"],
        "map_height": map_data["height"],
        "num_agents": len(agents),
        "optimal_cost": sum(agent["optimal_length"] for agent in agents),
        "solution_cost": None,
        "optimality_ratio": None,
        "is_valid": False,
        "time_taken": None,
        "error": None,
        "status": "failed",
    }

    problem = {
        "name": scen_name,
        "map": map_data,
        "agents": agents,
    }

    try:
        import signal

        def timeout_handler(signum, frame):
            raise TimeoutError("Solution exceeded time limit")

        # Set timeout to 5 minutes (300 seconds)
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(300)

        start_time = time.time()
        solution = program.solve_mapf(problem)
        end_time = time.time()

        # Cancel alarm
        signal.alarm(0)

        time_taken = end_time - start_time
        result["time_taken"] = time_taken

        if not isinstance(solution, dict):
            result["error"] = f"Invalid return type: {type(solution)}"
            result["status"] = "error"
            return result

        is_valid, error_message, total_cost = is_valid_solution(solution, problem)
        result["is_valid"] = is_valid
        result["solution_cost"] = total_cost

        if is_valid:
            result["status"] = "success"

            # Calculate optimality ratio
            if result["optimal_cost"] > 0 and total_cost > 0:
                result["optimality_ratio"] = result["optimal_cost"] / total_cost
        else:
            result["error"] = error_message
            result["status"] = "invalid"

    except TimeoutError as e:
        # Cancel alarm if timeout
        signal.alarm(0)
        result["error"] = "TIMEOUT (exceeded 5 minutes)"
        result["status"] = "timeout"
    except Exception as e:
        # Cancel alarm if exception
        signal.alarm(0)
        result["error"] = str(e)
        result["status"] = "error"

    return result


def main():
    """Main evaluation function"""
    print("=" * 80)
    print("🎯 MAPF BENCHMARK EVALUATION - Best Evolved Program")
    print("=" * 80)
    print()

    # Find the best program - check checkpoint 45
    best_program_paths = [
        "openevolve_output/best/best_program.py",
        "openevolve_output/checkpoints/checkpoint_50/best_program.py",
        "openevolve_output/checkpoints/checkpoint_45/best_program.py",
    ]

    best_program_path = None
    for path in best_program_paths:
        if os.path.exists(path):
            best_program_path = path
            break

    if not best_program_path:
        # Try to find latest checkpoint
        checkpoints = glob.glob("openevolve_output/checkpoints/checkpoint_*/best_program.py")
        if checkpoints:
            # Extract checkpoint numbers and sort
            checkpoint_nums = []
            for cp in checkpoints:
                try:
                    num = int(cp.split("checkpoint_")[1].split("/")[0])
                    checkpoint_nums.append((num, cp))
                except:
                    pass
            if checkpoint_nums:
                best_program_path = sorted(checkpoint_nums)[-1][1]
                print(f"📍 Using program from: {best_program_path}")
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

    # Check for metadata
    metadata_path = best_program_path.replace("best_program.py", "best_program_info.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            print(f"📊 Program metadata:")
            print(f"   - Score: {metadata.get('metrics', {}).get('combined_score', 'N/A')}")
            print(f"   - Generation: {metadata.get('generation', 'N/A')}")
            print(f"   - Iteration: {metadata.get('iteration', 'N/A')}")

    print()

    # Get all test scenarios
    scenarios = get_all_test_scenarios()
    print(f"📁 Found {len(scenarios)} test scenarios")
    print()

    # Evaluate each scenario
    all_results = []
    summary_stats = {
        "total_scenarios": len(scenarios),
        "successful": 0,
        "invalid": 0,
        "errors": 0,
        "timeouts": 0,
        "total_time": 0.0,
        "total_optimal_cost": 0.0,
        "total_solution_cost": 0.0,
        "optimality_ratios": [],
    }

    print("Running evaluations...")
    print("-" * 80)

    for i, scenario in enumerate(scenarios, 1):
        scen_name = scenario["scen_name"]
        num_agents = min(len(scenario["agents"]), 20)

        print(f"[{i:2d}/{len(scenarios)}] {scen_name:<35} ({num_agents:2d} agents) ... ", end="", flush=True)

        result = evaluate_scenario(program, scenario, max_agents=20)
        all_results.append(result)

        # Update summary stats
        if result["time_taken"]:
            summary_stats["total_time"] += result["time_taken"]

        if result["status"] == "success":
            summary_stats["successful"] += 1
            summary_stats["total_optimal_cost"] += result["optimal_cost"]
            summary_stats["total_solution_cost"] += result["solution_cost"]

            if result["optimality_ratio"]:
                summary_stats["optimality_ratios"].append(result["optimality_ratio"])

            print(f"✅ {result['optimality_ratio']:.2%} optimal ({result['time_taken']:.2f}s)")
        elif result["status"] == "invalid":
            summary_stats["invalid"] += 1
            error_preview = result.get("error", "Unknown")[:50]
            print(f"❌ INVALID ({error_preview})")
        elif result["status"] == "timeout":
            summary_stats["timeouts"] += 1
            print(f"⏱️  TIMEOUT (>5min)")
        else:
            summary_stats["errors"] += 1
            error_preview = result.get("error", "Unknown")[:30]
            print(f"💥 ERROR ({error_preview})")

    print()
    print("=" * 80)
    print("📊 SUMMARY RESULTS")
    print("=" * 80)

    # Print summary statistics
    total = summary_stats["total_scenarios"]
    successful = summary_stats["successful"]

    print(f"Total scenarios:            {total}")
    print(f"Successful:                 {successful} ({successful/total*100:.1f}%)")
    print(f"Invalid solutions:          {summary_stats['invalid']}")
    print(f"Timeouts:                   {summary_stats['timeouts']}")
    print(f"Errors:                     {summary_stats['errors']}")
    print(f"Total evaluation time:      {summary_stats['total_time']:.1f}s")
    print(f"Average time per scenario:  {summary_stats['total_time']/total:.2f}s")
    print()

    if summary_stats["optimality_ratios"]:
        ratios = summary_stats["optimality_ratios"]
        avg_opt = sum(ratios) / len(ratios)

        print("🎯 OPTIMALITY ANALYSIS:")
        print(f"Average optimality ratio:   {avg_opt:.2%}")
        print(f"Best optimality:            {max(ratios):.2%}")
        print(f"Worst optimality:           {min(ratios):.2%}")

        # Optimality buckets
        excellent = sum(1 for r in ratios if r >= 0.95)
        good = sum(1 for r in ratios if 0.85 <= r < 0.95)
        fair = sum(1 for r in ratios if 0.75 <= r < 0.85)
        poor = sum(1 for r in ratios if r < 0.75)

        print()
        print("Optimality distribution:")
        print(f"  Excellent (≥95%):         {excellent}/{len(ratios)} ({excellent/len(ratios)*100:.1f}%)")
        print(f"  Good (85-95%):            {good}/{len(ratios)} ({good/len(ratios)*100:.1f}%)")
        print(f"  Fair (75-85%):            {fair}/{len(ratios)} ({fair/len(ratios)*100:.1f}%)")
        print(f"  Poor (<75%):              {poor}/{len(ratios)} ({poor/len(ratios)*100:.1f}%)")

    print()
    print("=" * 80)
    print("📋 DETAILED RESULTS")
    print("=" * 80)
    print()

    # Sort results by status and optimality
    successful_results = [r for r in all_results if r["status"] == "success"]
    failed_results = [r for r in all_results if r["status"] != "success"]

    # Sort successful by optimality (best first)
    successful_results.sort(key=lambda x: x.get("optimality_ratio", 0), reverse=True)

    if successful_results:
        print("✅ SUCCESSFUL SCENARIOS:")
        print(f"{'Scenario':<40} {'Agents':>6} {'Map':>12} {'Optimal':>8} {'Solution':>8} {'Ratio':>8} {'Time':>8}")
        print("-" * 80)

        for result in successful_results:
            map_size = f"{result['map_width']}x{result['map_height']}"
            opt_str = f"{result['optimality_ratio']:.2%}" if result['optimality_ratio'] else "N/A"

            print(f"{result['scenario']:<40} {result['num_agents']:>6} {map_size:>12} "
                  f"{result['optimal_cost']:>8.1f} {result['solution_cost']:>8.1f} "
                  f"{opt_str:>8} {result['time_taken']:>7.2f}s")

    if failed_results:
        print()
        print("❌ FAILED SCENARIOS:")
        print(f"{'Scenario':<40} {'Agents':>6} {'Status':>12} {'Error':<30}")
        print("-" * 80)

        for result in failed_results:
            error_str = (result.get("error", "Unknown")[:28] + "..") if result.get("error") and len(result.get("error", "")) > 30 else result.get("error", "Unknown")
            print(f"{result['scenario']:<40} {result['num_agents']:>6} {result['status']:>12} {error_str:<30}")

    # Save results to JSON
    output_file = "best_program_evaluation_results.json"
    results_data = {
        "program_path": best_program_path,
        "timestamp": time.time(),
        "summary": summary_stats,
        "detailed_results": all_results,
    }

    with open(output_file, "w") as f:
        json.dump(results_data, f, indent=2)

    print()
    print("=" * 80)
    print(f"💾 Detailed results saved to: {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
