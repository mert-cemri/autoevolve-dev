"""
Evaluator for the mapf problem
"""

import importlib.util
import os
import time
import traceback
from openevolve.evaluation_result import EvaluationResult


def get_test_scenarios():
    """
    Get the test scenarios for evaluation.
    Returns list of scenario data, where each scenario is a complete MAPF problem.

    To keep evaluation time reasonable, we select only 2 scenarios per map.
    """
    import glob
    from collections import defaultdict

    test_cases_dir = os.path.join(os.path.dirname(__file__), "test_cases")
    scen_dir = os.path.join(test_cases_dir, "scen-random")
    map_dir = os.path.join(test_cases_dir, "mapf-map")

    # Get all scenario files
    scen_files = glob.glob(os.path.join(scen_dir, "*.scen"))
    scen_files = sorted(scen_files)

    # Group scenarios by map name
    scenarios_by_map = defaultdict(list)
    for scen_file in scen_files:
        # Extract map name (e.g., "Berlin_1_256" from "Berlin_1_256-random-1.scen")
        basename = os.path.basename(scen_file)
        map_name = (
            basename.rsplit("-random-", 1)[0]
            if "-random-" in basename
            else basename.rsplit(".", 1)[0]
        )
        scenarios_by_map[map_name].append(scen_file)

    # Select up to 2 scenarios per map
    selected_scenarios = []
    for map_name, map_scen_files in sorted(scenarios_by_map.items()):
        for scen_file in map_scen_files[:2]:  # Take first 2 scenarios per map
            scenario_data = parse_scenario_file(scen_file, map_dir)
            if scenario_data:
                selected_scenarios.append(scenario_data)

    # TODO: REMOVE THIS - Fast development mode: randomly sample 5 scenarios
    import random

    if len(selected_scenarios) > 5:
        random.seed(42)  # Fixed seed for reproducibility during development
        selected_scenarios = random.sample(selected_scenarios, 5)

    return selected_scenarios


def parse_map_file(map_path):
    """
    Parse a .map file in MovingAI format

    Returns dict with map data
    """
    try:
        with open(map_path, "r") as f:
            lines = f.readlines()

        # Parse header
        type_line = lines[0].strip()
        height_line = lines[1].strip()
        width_line = lines[2].strip()
        map_line = lines[3].strip()

        height = int(height_line.split()[1])
        width = int(width_line.split()[1])

        # Parse grid (starting from line 4)
        grid = []
        for i in range(4, 4 + height):
            if i < len(lines):
                grid.append(list(lines[i].rstrip("\n")))

        return {"width": width, "height": height, "grid": grid}
    except Exception as e:
        print(f"Error parsing map file {map_path}: {e}")
        return None


def parse_scenario_file(scen_path, map_dir):
    """
    Parse a .scen file and return a complete MAPF scenario.

    Each line in the scenario file represents one agent's start/goal pair.
    All agents in the file constitute a single MAPF problem instance.

    Args:
        scen_path: Path to scenario file
        map_dir: Directory containing map files

    Returns dict with scenario metadata and list of agent data, or None on error
    """
    try:
        with open(scen_path, "r") as f:
            lines = f.readlines()

        agents = []
        map_filename = None
        map_data = None

        for line in lines[1:]:  # Skip version line
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) < 9:
                continue

            bucket = int(parts[0])
            line_map = parts[1]
            map_width = int(parts[2])
            map_height = int(parts[3])
            start_x = int(parts[4])
            start_y = int(parts[5])
            goal_x = int(parts[6])
            goal_y = int(parts[7])
            optimal_length = float(parts[8])

            # Load map on first agent (all agents should reference same map)
            if map_filename is None:
                map_filename = line_map
                map_path = os.path.join(map_dir, map_filename)
                map_data = parse_map_file(map_path)
                if map_data is None:
                    return None

            # Add agent data
            agents.append(
                {
                    "name": f"agent{len(agents)}",
                    "start": [start_x, start_y],
                    "goal": [goal_x, goal_y],
                    "optimal_length": optimal_length,
                }
            )

        if not agents or map_data is None:
            return None

        return {
            "scen_name": os.path.basename(scen_path),
            "map": map_data,
            "agents": agents,
        }

    except Exception as e:
        print(f"Error parsing scenario file {scen_path}: {e}")
        return None


def is_valid_solution(solution, problem):
    """
    Check if a MAPF solution is valid

    Args:
        solution: Dict mapping agent name -> path (list of [x, y] positions)
        problem: Problem dict with 'map' and 'agents'

    Returns:
        Tuple of (is_valid, error_message, cost)
    """
    if not isinstance(solution, dict):
        return False, "Solution must be a dictionary", 0

    map_data = problem["map"]
    agents = problem["agents"]
    grid = map_data["grid"]
    width = map_data["width"]
    height = map_data["height"]

    # Check all agents have paths
    agent_names = {agent["name"] for agent in agents}
    solution_names = set(solution.keys())

    if agent_names != solution_names:
        missing = agent_names - solution_names
        extra = solution_names - agent_names
        if missing:
            return False, f"Missing paths for agents: {missing}", 0
        if extra:
            return False, f"Extra agents in solution: {extra}", 0

    def is_passable(x, y):
        """Check if a position is valid and passable"""
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        if y >= len(grid) or x >= len(grid[y]):
            return False
        cell = grid[y][x]
        # Passable: '.' or 'G' (ground), 'S' (swamp)
        # Not passable: '@', 'O' (out of bounds), 'T' (trees), 'W' (water)
        return cell in [".", "G", "S"]

    # Validate each agent's path
    total_cost = 0
    max_timesteps = 0

    for agent in agents:
        agent_name = agent["name"]
        start = agent["start"]
        goal = agent["goal"]
        path = solution[agent_name]

        if not isinstance(path, list) or len(path) == 0:
            return (
                False,
                f"Agent {agent_name} has invalid path (must be non-empty list)",
                0,
            )

        # Check path format
        for i, pos in enumerate(path):
            if not isinstance(pos, list) or len(pos) != 2:
                return (
                    False,
                    f"Agent {agent_name} path position {i} is not [x, y] format",
                    0,
                )

        # Check start position
        if path[0] != start:
            return (
                False,
                f"Agent {agent_name} path doesn't start at {start}, starts at {path[0]}",
                0,
            )

        # Check goal position
        if path[-1] != goal:
            return (
                False,
                f"Agent {agent_name} path doesn't reach goal {goal}, ends at {path[-1]}",
                0,
            )

        # Check all positions are valid and passable
        for i, pos in enumerate(path):
            x, y = pos
            if not is_passable(x, y):
                return (
                    False,
                    f"Agent {agent_name} at timestep {i} is at invalid position {pos}",
                    0,
                )

        # Check consecutive positions are adjacent (4-connected or wait)
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx, dy = abs(x2 - x1), abs(y2 - y1)

            # Valid moves: wait (0,0), up/down (0,1), left/right (1,0)
            if not (
                (dx == 0 and dy == 0) or (dx == 1 and dy == 0) or (dx == 0 and dy == 1)
            ):
                return (
                    False,
                    f"Agent {agent_name} makes invalid move from {path[i]} to {path[i+1]} at timestep {i}",
                    0,
                )

        # Calculate cost (assuming unit costs)
        # Cost is number of moves (path length - 1)
        cost = len(path) - 1
        total_cost += cost
        max_timesteps = max(max_timesteps, len(path))

    # Check for conflicts
    # Vertex conflict: two agents at same location at same time
    for t in range(max_timesteps):
        positions_at_t = {}
        for agent in agents:
            agent_name = agent["name"]
            path = solution[agent_name]

            # Get position at time t (if path ended, agent stays at goal)
            if t < len(path):
                pos = tuple(path[t])
            else:
                pos = tuple(path[-1])

            if pos in positions_at_t:
                return (
                    False,
                    f"Vertex conflict at timestep {t}: agents {positions_at_t[pos]} and {agent_name} both at {pos}",
                    0,
                )

            positions_at_t[pos] = agent_name

    # Edge conflict: two agents swapping positions
    for t in range(max_timesteps - 1):
        edges_at_t = {}
        for agent in agents:
            agent_name = agent["name"]
            path = solution[agent_name]

            # Get positions at time t and t+1
            if t < len(path):
                pos1 = tuple(path[t])
            else:
                pos1 = tuple(path[-1])

            if t + 1 < len(path):
                pos2 = tuple(path[t + 1])
            else:
                pos2 = tuple(path[-1])

            edge = (pos1, pos2)
            reverse_edge = (pos2, pos1)

            if reverse_edge in edges_at_t:
                return (
                    False,
                    f"Edge conflict at timestep {t}: agents {edges_at_t[reverse_edge]} and {agent_name} swap positions {pos1}<->{pos2}",
                    0,
                )

            edges_at_t[edge] = agent_name

    return True, "", total_cost




def evaluate(program_path):
    """
    Evaluate the program on MAPF benchmark scenarios.

    Each scenario file represents a single complete problem with N agents.
    We solve each problem once and track success/failure.

    Args:
        program_path: Path to the program file

    Returns:
        EvaluationResult with metrics and artifacts
    """
    score = 0.0
    time_taken = 0.0

    try:
        # Load the program
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        # Check if the required function exists
        if not hasattr(program, "solve_mapf"):
            print(f"Error: program does not have 'solve_mapf' function")

            error_artifacts = {
                "error_type": "MissingFunction",
                "error_message": "Program is missing required 'solve_mapf' function",
                "suggestion": "Make sure your program includes a function named 'solve_mapf' that takes a problem dict and returns a solution dict",
            }

            return EvaluationResult(
                metrics={
                    "score": score,
                    "time_taken": time_taken,
                    "combined_score": score,
                },
                artifacts=error_artifacts,
            )

        scenarios = get_test_scenarios()

        if not scenarios:
            error_artifacts = {
                "error_type": "NoTestCases",
                "error_message": "No test scenarios found",
                "suggestion": "Check that test_cases directory contains map and scenario files",
            }

            return EvaluationResult(
                metrics={"score": 0.0, "time_taken": 0.0, "combined_score": 0.0},
                artifacts=error_artifacts,
            )

        total_problems_attempted = 0
        total_problems_solved = 0
        total_problems_timeout = 0
        total_problems_failed = 0
        optimality_sum = 0.0
        scenario_results = []

        # Solve each scenario as a complete problem
        for scenario in scenarios:
            scen_name = scenario["scen_name"]
            map_data = scenario["map"]
            all_agents = scenario["agents"]

            # TODO: REMOVE THIS - Limit to 20 agents for faster development
            # Change back to using all_agents for production
            agents_to_use = all_agents[:20]

            # Calculate optimal cost (sum of individual optimal paths)
            optimal_cost = sum(agent["optimal_length"] for agent in agents_to_use)

            problem = {
                "name": scen_name,
                "map": map_data,
                "agents": agents_to_use,
                "optimal_cost": optimal_cost,
            }

            total_problems_attempted += 1

            try:
                # Call the solver directly (openevolve handles timeout)
                time_start = time.time()
                solution = program.solve_mapf(problem)
                time_end = time.time()
                time_taken += time_end - time_start

                is_valid, error_message, total_cost = is_valid_solution(
                    solution, problem
                )

                if is_valid:
                    total_problems_solved += 1

                    # Calculate optimality ratio
                    if optimal_cost > 0 and total_cost > 0:
                        optimality_ratio = optimal_cost / total_cost
                        optimality_sum += optimality_ratio
                        scenario_results.append(
                            f"{scen_name}: SOLVED ({len(agents_to_use)} agents, optimality: {optimality_ratio:.2%})"
                        )
                    else:
                        scenario_results.append(
                            f"{scen_name}: SOLVED ({len(agents_to_use)} agents)"
                        )
                else:
                    total_problems_failed += 1
                    scenario_results.append(
                        f"{scen_name}: FAILED ({len(agents_to_use)} agents) - {error_message}"
                    )

            except Exception as e:
                total_problems_failed += 1
                scenario_results.append(
                    f"{scen_name}: ERROR ({len(agents_to_use)} agents) - {str(e)}"
                )

        # Calculate metrics
        avg_optimality = (
            float(optimality_sum / total_problems_solved)
            if total_problems_solved > 0
            else 0.0
        )
        success_rate = (
            float(total_problems_solved / total_problems_attempted)
            if total_problems_attempted > 0
            else 0.0
        )

        # Score based on number of problems solved and optimality
        # Each solved problem contributes, weighted by optimality
        score = float(total_problems_solved * avg_optimality)

        # Return result
        artifacts = {
            "total_problems_attempted": total_problems_attempted,
            "total_problems_solved": total_problems_solved,
            "total_problems_timeout": total_problems_timeout,
            "total_problems_failed": total_problems_failed,
            "success_rate": f"{success_rate:.2%}",
            "avg_optimality": f"{avg_optimality:.2%}",
            "time_taken": f"{time_taken:.2f}s",
            "scenario_results": scenario_results[:50],  # Show more results
        }

        return EvaluationResult(
            metrics={"score": score, "time_taken": time_taken, "combined_score": score},
            artifacts=artifacts,
        )
    except Exception as e:
        print(f"Evaluation failed completely: {str(e)}")
        print(traceback.format_exc())

        # Create error artifacts
        error_artifacts = {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "full_traceback": traceback.format_exc(),
            "suggestion": "Check for syntax errors or missing imports in the generated code",
        }

        return EvaluationResult(
            metrics={
                "score": 0.0,
                "time_taken": 0.0,
                "combined_score": 0.0,
                "error": str(e),
            },
            artifacts=error_artifacts,
        )
