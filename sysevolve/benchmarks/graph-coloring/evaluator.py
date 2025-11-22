"""
Evaluator for the graph coloring example
"""

import importlib.util
import os
import numpy as np
import time
import concurrent.futures
import traceback
import signal
from openevolve.evaluation_result import EvaluationResult


def get_test_graphs():
    """
    Get the test graphs for evaluation
    """
    import os
    import glob

    test_graphs = []
    test_cases_dir = os.path.join(os.path.dirname(__file__), "test_cases")

    # Get all .txt files in test_cases directory
    for file_path in glob.glob(os.path.join(test_cases_dir, "*.txt")):
        graph_data = parse_graph_file(file_path)
        if graph_data:
            test_graphs.append(graph_data)

    return test_graphs


def parse_graph_file(file_path):
    """
    Parse a graph file in DIMACS format

    Format:
    c <comment lines>
    p edge <num_vertices> <num_edges>
    e <vertex1> <vertex2>

    Returns dict with graph data including adjacency list format
    """
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()

        filename = os.path.basename(file_path)
        name = filename.replace('.txt', '')

        num_vertices = 0
        num_edges = 0
        edges = []
        optimal_colors = None
        known_lower_bound = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith('c best k'):
                # Extract optimal coloring info
                parts = line.split()
                if len(parts) >= 3:
                    optimal_colors = int(parts[3])
            elif line.startswith('c chi'):
                # Alternative format for optimal colors
                parts = line.split()
                if len(parts) >= 2:
                    if optimal_colors is None:
                        optimal_colors = int(parts[2])
            elif line.startswith('p edge'):
                # Problem line: p edge <vertices> <edges>
                parts = line.split()
                num_vertices = int(parts[2])
                num_edges = int(parts[3])
            elif line.startswith('p col'):
                # Problem line: p col <vertices> <edges> (alternative format)
                parts = line.split()
                num_vertices = int(parts[2])
                num_edges = int(parts[3])
            elif line.startswith('e'):
                # Edge line: e <vertex1> <vertex2>
                parts = line.split()
                v1, v2 = int(parts[1]), int(parts[2])
                edges.append((v1, v2))

        # Convert edge list to adjacency list format
        graph = {}
        for i in range(1, num_vertices + 1):
            graph[i] = []

        for v1, v2 in edges:
            if v1 in graph and v2 in graph:
                graph[v1].append(v2)
                graph[v2].append(v1)

        return {
            'name': name,
            'num_vertices': num_vertices,
            'num_edges': num_edges,
            'graph': graph,
            'optimal_colors_used': optimal_colors,
            'known_lower_bound': known_lower_bound
        }

    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None


def is_valid_coloring(coloring, graph):
    """
    Check if the coloring is valid

    Args:
        coloring: Dict mapping vertex -> color
        graph: Dict mapping vertex -> list of neighbors

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(coloring, dict):
        return False, "Coloring must be a dictionary"

    # Check that all vertices are colored
    graph_vertices = set(graph.keys())
    colored_vertices = set(coloring.keys())

    if graph_vertices != colored_vertices:
        missing = graph_vertices - colored_vertices
        extra = colored_vertices - graph_vertices
        if missing:
            return False, f"Missing coloring for vertices: {sorted(missing)}"
        if extra:
            return False, f"Extra vertices in coloring: {sorted(extra)}"

    # Check that adjacent vertices have different colors
    for vertex, neighbors in graph.items():
        vertex_color = coloring[vertex]
        for neighbor in neighbors:
            if neighbor in coloring and coloring[neighbor] == vertex_color:
                return False, f"Adjacent vertices {vertex} and {neighbor} have same color {vertex_color}"

    return True, ""


def evaluate(program_path):
    """
    Evaluate the program by running it multiple times and checking how close
    it gets to the known global minimum.

    Args:
        program_path: Path to the program file

    Returns:
        Dictionary of metrics
    """
    # Known global minimum (approximate)
    validity_score = 0.0
    optimality_score = 0.0
    combined_score = 0.0
    time_taken = 0.0

    try:
        # Load the program
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        # Check if the required function exists
        if not hasattr(program, "color_graph"):
            print(f"Error: program does not have 'color_graph' function")

            error_artifacts = {
                "error_type": "MissingFunction",
                "error_message": "Program is missing required 'color_graph' function",
                "suggestion": "Make sure your program includes a function named 'color_graph' that takes (num_vertices, num_edges, graph) and returns a coloring dict"
            }

            return EvaluationResult(
                metrics={
                    "validity_score": validity_score,
                    "reliability_score": validity_score,
                    "optimality_score": optimality_score,
                    "combined_score": combined_score,
                    "time_taken": time_taken,
                },
                artifacts=error_artifacts
            )

        test_graphs = get_test_graphs()

        valid_count = 0
        failures = []
        # assume graph is a dict
        optimality_sum = 0.0
        for graph_data in test_graphs:
            try:
                chi_star = graph_data.get("optimal_colors_used", 0)
                known_lower_bound = graph_data.get("known_lower_bound", 0)
                num_vertices = graph_data.get("num_vertices", 0)
                num_edges = graph_data.get("num_edges", 0)
                graph = graph_data.get("graph", [])
                time_start = time.time()
                graph_coloring = program.color_graph(
                    num_vertices, num_edges, graph)
                time_end = time.time()
                time_taken += time_end - time_start
                is_valid, error_message = is_valid_coloring(
                    graph_coloring, graph)

                if is_valid:
                    valid_count += 1
                    colors_used = len(set(graph_coloring.values()))

                    if colors_used > 0:
                        if chi_star is not None:
                            optimality_sum += chi_star / colors_used
                        elif known_lower_bound is not None:
                            optimality_sum += known_lower_bound / colors_used
                        else:
                            optimality_sum += 0.0
                    else:
                        optimality_sum += 0.0
                else:
                    failures.append(
                        f"Graph {graph_data['name']} is not valid: {error_message}")
            except Exception as e:
                print(f"Trial {graph_data['name']}: {str(e)}")
                failures.append(
                    f"Graph {graph_data['name']} failed with exception: {str(e)}")
                continue

        validity_score = float(valid_count / len(test_graphs))
        optimality_score = float(optimality_sum / max(valid_count, 1))
        # combined_score = float(validity_score * 0.8 + 0.2 * optimality_score)
        combined_score = float(validity_score * optimality_score)
        # # boost
        combined_score = combined_score ** 1.5

        # If all trials failed, return zero scores
        if valid_count == 0:
            error_artifacts = {
                "error_type": "AllTrialsFailed",
                "error_message": f"All {len(test_graphs)} trials failed - common issues: timeouts, crashes, or invalid return values",
                "suggestion": "Check for syntax errors or missing imports in the generated code or any errors which might prevent running"
            }

            return EvaluationResult(
                metrics={
                    "validity_score": validity_score,
                    "reliability_score": validity_score,
                    "optimality_score": optimality_score,
                    "combined_score": combined_score,
                    "time_taken": time_taken,
                },
                artifacts=error_artifacts
            )

        # Calculate combined score that prioritizes valid colorings with fewer colors
        artifacts = {
            "coloring_summary": f"Valid: {valid_count}/{len(test_graphs)}",
            "time_taken": time_taken,
            "efficiency_analysis": f"Validity: {validity_score:.2%}, optimality: {optimality_score:.2%}",
            "failures": failures if failures else "None",
        }

        return EvaluationResult(
            metrics={
                "validity_score": validity_score,
                "reliability_score": validity_score,
                "optimality_score": optimality_score,
                "time_taken": time_taken,
                "combined_score": combined_score,
            },
            artifacts=artifacts
        )
    except Exception as e:
        print(f"Evaluation failed completely: {str(e)}")
        print(traceback.format_exc())

        # Create error artifacts
        error_artifacts = {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "full_traceback": traceback.format_exc(),
            "suggestion": "Check for syntax errors or missing imports in the generated code"
        }

        return EvaluationResult(
            metrics={
                "validity_score": 0.0,
                "optimality_score": 0.0,
                "combined_score": 0.0,
                "time_taken": 0.0,
                "error": str(e),
            },
            artifacts=error_artifacts
        )


# Stage-based evaluation for cascade evaluation
def evaluate_stage1(program_path):
    """First stage evaluation - quick validation for graph coloring"""
    try:
        # Load the program
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        # Check if the required function exists
        if not hasattr(program, "color_graph"):
            print(f"Stage 1 validation: Program does not have 'color_graph' function")

            error_artifacts = {
                "error_type": "MissingFunction",
                "error_message": "Stage 1: Program is missing required 'color_graph' function",
                "suggestion": "Make sure your program includes a function named 'color_graph' that takes a graph dict and returns a coloring dict"
            }

            return EvaluationResult(
                metrics={
                    "runs_successfully": 0.0,
                    "combined_score": 0.0,
                    "error": "Missing color_graph function"
                },
                artifacts=error_artifacts
            )

        # Simple test case - a triangle graph (requires 3 colors)
        test_graph = {
            "num_vertices": 3,
            "num_edges": 3,
            "graph": {
                1: [2, 3],
                2: [1, 3],
                3: [1, 2]
            }
        }

        try:
            # Run the coloring function with a short timeout
            result = program.color_graph(
                test_graph["num_vertices"], test_graph["num_edges"], test_graph["graph"])

            # Validate the result format
            if not isinstance(result, dict):
                error_artifacts = {
                    "error_type": "InvalidReturnType",
                    "error_message": f"Stage 1: Function returned {type(result)}, expected dict",
                    "suggestion": "color_graph() must return a dictionary mapping vertex -> color"
                }

                return EvaluationResult(
                    metrics={
                        "runs_successfully": 0.0,
                        "combined_score": 0.0,
                        "error": "Invalid result format"
                    },
                    artifacts=error_artifacts
                )

            # Check if the coloring is valid
            is_valid, error_message = is_valid_coloring(
                result, test_graph["graph"])

            if not is_valid:
                error_artifacts = {
                    "error_type": "InvalidColoring",
                    "error_message": f"Stage 1: {error_message}",
                    "suggestion": "Ensure adjacent vertices have different colors and all vertices are colored"
                }

                return EvaluationResult(
                    metrics={
                        "runs_successfully": 0.5,  # Function ran but produced invalid result
                        "combined_score": 0.0,
                        "error": "Invalid coloring"
                    },
                    artifacts=error_artifacts
                )

            # Calculate number of colors used
            colors_used = len(set(result.values()))
            optimal_colors = 3  # Triangle needs 3 colors

            # Score based on validity and optimality
            validity_score = 1.0  # Valid coloring
            optimality_score = optimal_colors / colors_used if colors_used > 0 else 0.0
            combined_score = validity_score * optimality_score

            stage1_artifacts = {
                "stage1_result": f"Valid coloring with {colors_used} colors (optimal: {optimal_colors})",
                "coloring": str(result),
                "test_graph": "triangle (3 vertices, 3 edges)"
            }

            return EvaluationResult(
                metrics={
                    "runs_successfully": 1.0,
                    "validity_score": validity_score,
                    "optimality_score": optimality_score,
                    "combined_score": combined_score,
                },
                artifacts=stage1_artifacts
            )

        except Exception as e:
            print(f"Stage 1 evaluation failed: {e}")
            print(traceback.format_exc())

            error_artifacts = {
                "error_type": type(e).__name__,
                "error_message": f"Stage 1: {str(e)}",
                "full_traceback": traceback.format_exc(),
                "suggestion": "Function crashed during execution. Check for syntax errors or runtime issues"
            }

            return EvaluationResult(
                metrics={
                    "runs_successfully": 0.0,
                    "combined_score": 0.0,
                    "error": str(e)
                },
                artifacts=error_artifacts
            )

    except Exception as e:
        print(f"Stage 1 evaluation failed: {e}")
        print(traceback.format_exc())

        error_artifacts = {
            "error_type": type(e).__name__,
            "error_message": f"Stage 1 outer exception: {str(e)}",
            "full_traceback": traceback.format_exc(),
            "suggestion": "Critical error during stage 1 evaluation. Check program syntax and imports"
        }

        return EvaluationResult(
            metrics={
                "runs_successfully": 0.0,
                "combined_score": 0.0,
                "error": str(e)
            },
            artifacts=error_artifacts
        )


def evaluate_stage2(program_path):
    """Second stage evaluation with more thorough testing"""
    try:
        # Load the program
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        # Check if the required function exists
        if not hasattr(program, "color_graph"):
            return EvaluationResult(
                metrics={"combined_score": 0.0,
                         "error": "Missing color_graph function"},
                artifacts={
                    "error_message": "Stage 2: Program is missing required 'color_graph' function"}
            )

        test_graphs = [
            {
                "name": "triangle",
                "num_vertices": 3,
                "num_edges": 3,
                "graph": {1: [2, 3], 2: [1, 3], 3: [1, 2]},
                "optimal": 3
            },
            {
                "name": "square_cycle",
                "num_vertices": 4,
                "num_edges": 4,
                "graph": {1: [2, 4], 2: [1, 3], 3: [2, 4], 4: [3, 1]},
                "optimal": 2
            },
            {
                "name": "path",
                "num_vertices": 4,
                "num_edges": 3,
                "graph": {1: [2], 2: [1, 3], 3: [2, 4], 4: [3]},
                "optimal": 2
            }
        ]

        valid_count = 0
        total_optimality = 0.0
        failures = []

        for test_case in test_graphs:
            graph = test_case["graph"]
            optimal = test_case["optimal"]
            name = test_case["name"]
            num_vertices = test_case["num_vertices"]
            num_edges = test_case["num_edges"]

            try:
                result = program.color_graph(num_vertices, num_edges, graph)

                if not isinstance(result, dict):
                    failures.append(
                        f"{name}: Invalid return type {type(result)}")
                    continue

                is_valid, error_msg = is_valid_coloring(result, graph)

                if is_valid:
                    valid_count += 1
                    colors_used = len(set(result.values()))
                    optimality = optimal / colors_used if colors_used > 0 else 0.0
                    total_optimality += optimality
                else:
                    failures.append(f"{name}: {error_msg}")

            except Exception as e:
                failures.append(f"{name}: Exception - {str(e)}")

        validity_score = valid_count / len(test_graphs)
        optimality_score = total_optimality / max(valid_count, 1)
        combined_score = validity_score * optimality_score

        artifacts = {
            "stage2_summary": f"Valid: {valid_count}/{len(test_graphs)}, Avg optimality: {optimality_score:.2f}",
            "failures": failures if failures else "None",
            "test_cases": [tc["name"] for tc in test_graphs]
        }

        return EvaluationResult(
            metrics={
                "validity_score": validity_score,
                "optimality_score": optimality_score,
                "combined_score": combined_score,
            },
            artifacts=artifacts
        )

    except Exception as e:
        return EvaluationResult(
            metrics={"combined_score": 0.0, "error": str(e)},
            artifacts={
                "error_message": f"Stage 2: Critical error - {str(e)}", "traceback": traceback.format_exc()}
        )


def evaluate_stage3(program_path):
    """Third stage evaluation - full evaluation with challenging test cases"""
    return evaluate(program_path)
