#!/usr/bin/env python3
"""
Evaluate the best program from openevolve_output_from_naive and create comparison table
"""

from evaluator import parse_graph_file, is_valid_coloring
import sys
import os
import importlib.util
import time
import glob
from typing import Dict
import signal

def timeout_handler(signum, frame):
    raise TimeoutError("Execution timed out")

def load_program(program_path: str):
    """Load the program from file"""
    spec = importlib.util.spec_from_file_location("program", program_path)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    return program

def evaluate_with_timeout(program, graph_data: Dict, timeout_seconds: int = 300) -> Dict:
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
        "status": "failed",
    }

    try:
        # Set alarm for timeout
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_seconds)

        start_time = time.time()
        graph_coloring = program.color_graph(
            graph_data["num_vertices"], graph_data["num_edges"], graph_data["graph"]
        )
        end_time = time.time()

        # Cancel alarm
        signal.alarm(0)

        time_taken = end_time - start_time
        result["time_taken"] = time_taken

        if not isinstance(graph_coloring, dict):
            result["error"] = f"Invalid return type: {type(graph_coloring)}"
            return result

        is_valid, error_message = is_valid_coloring(graph_coloring, graph_data["graph"])
        result["is_valid"] = is_valid

        if is_valid:
            colors_used = len(set(graph_coloring.values()))
            result["colors_used"] = colors_used
            result["status"] = "success"
        else:
            result["error"] = error_message
            result["status"] = "invalid"

    except TimeoutError:
        signal.alarm(0)
        result["status"] = "timeout"
        result["error"] = f"Execution exceeded {timeout_seconds}s timeout"
    except Exception as e:
        signal.alarm(0)
        result["error"] = str(e)
        result["status"] = "error"

    return result

# Load best program from openevolve_output_from_naive
best_program_path = 'openevolve_output_from_naive/best/best_program.py'
print(f'Loading program from: {best_program_path}')
program = load_program(best_program_path)
print('✓ Program loaded\n')

# Get all test cases
test_files = sorted(glob.glob('test_cases/*.txt'))
print(f'Evaluating {len(test_files)} test cases...\n')

all_results = []
for i, test_file in enumerate(test_files, 1):
    filename = os.path.basename(test_file).replace('.txt', '')
    print(f'[{i:2d}/{len(test_files)}] {filename:<20}', end=' ... ', flush=True)

    graph_data = parse_graph_file(test_file)
    if not graph_data:
        print(f'PARSE ERROR')
        continue

    result = evaluate_with_timeout(program, graph_data, timeout_seconds=300)
    all_results.append(result)

    if result['status'] == 'success':
        opt_str = ''
        if result['optimal_colors']:
            opt_str = f" (opt: {result['optimal_colors']})"
        print(f"✓ {result['colors_used']} colors{opt_str} in {result['time_taken']:.2f}s")
    elif result['status'] == 'timeout':
        print(f"⏰ TIMEOUT")
    elif result['status'] == 'invalid':
        print(f"✗ INVALID")
    else:
        print(f"✗ ERROR")

print('\n' + '='*80)
print('Creating comparison table...')
print('='*80 + '\n')

# Create comparison table
table_lines = []
table_lines.append("GRAPH COLORING: EVOLVED PROGRAM vs SOTA FRONTIER")
table_lines.append("=" * 100)
table_lines.append("")
table_lines.append("Program: openevolve_output_from_naive/best/best_program.py")
table_lines.append("Algorithm: DSATUR with Kempe-chain post-optimization")
table_lines.append("")
table_lines.append("=" * 100)
table_lines.append("")
table_lines.append(f"{'Test Case':<20} {'Vertices':>8} {'Edges':>10} {'SOTA':>8} {'Evolved':>8} {'Gap':>8} {'Time(s)':>10} {'Status':<10}")
table_lines.append("-" * 100)

successful = 0
total_gap = 0
gap_count = 0

for result in all_results:
    test_name = result['name']
    vertices = result['num_vertices']
    edges = result['num_edges']
    sota = result['optimal_colors'] if result['optimal_colors'] else '-'
    evolved = result['colors_used'] if result['colors_used'] else '-'

    gap = ''
    if result['status'] == 'success' and result['optimal_colors']:
        gap_val = result['colors_used'] - result['optimal_colors']
        gap = f"+{gap_val}" if gap_val > 0 else str(gap_val)
        total_gap += gap_val
        gap_count += 1

    time_str = f"{result['time_taken']:.2f}" if result['time_taken'] else '-'
    status = result['status'].upper()

    if result['status'] == 'success':
        successful += 1

    table_lines.append(f"{test_name:<20} {vertices:>8} {edges:>10} {str(sota):>8} {str(evolved):>8} {gap:>8} {time_str:>10} {status:<10}")

table_lines.append("-" * 100)
table_lines.append("")
table_lines.append("SUMMARY")
table_lines.append("-" * 100)
table_lines.append(f"Total test cases:           {len(all_results)}")
table_lines.append(f"Successful evaluations:     {successful}")
table_lines.append(f"Success rate:               {successful/len(all_results)*100:.1f}%")

if gap_count > 0:
    table_lines.append(f"Average gap from SOTA:      +{total_gap/gap_count:.2f} colors")
    table_lines.append(f"Cases with known SOTA:      {gap_count}")

total_time = sum(r['time_taken'] for r in all_results if r['time_taken'])
table_lines.append(f"Total evaluation time:      {total_time:.2f}s")

table_lines.append("")
table_lines.append("=" * 100)
table_lines.append("")
table_lines.append("NOTES:")
table_lines.append("- SOTA values are chromatic numbers (optimal colorings) from DIMACS benchmarks")
table_lines.append("- Gap = Evolved - SOTA (lower is better, 0 means optimal)")
table_lines.append("- '-' indicates unknown SOTA value")
table_lines.append("- Timeout set to 300 seconds per test case")
table_lines.append("")

# Write to file
output_file = 'naive_program_comparison.txt'
with open(output_file, 'w') as f:
    f.write('\n'.join(table_lines))

print('\n'.join(table_lines))
print(f"\n✓ Results saved to: {output_file}")
