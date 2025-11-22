# EVOLVE-BLOCK-START
def solve_mapf(problem):
    """
    Solve MAPF problem using prioritized planning with space-time A*.

    Args:
        problem: dict with 'map', 'agents'

    Returns:
        dict mapping agent name to path (list of [x, y] positions)
    """
    import heapq

    map_data = problem['map']
    grid = map_data['grid']
    width = map_data['width']
    height = map_data['height']
    agents = problem['agents']

    def is_valid(x, y):
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        if y >= len(grid) or x >= len(grid[y]):
            return False
        return grid[y][x] in ['.', 'G', 'S']

    # Space-time reservations: (x, y, t) -> agent_name
    vertex_reservations = {}
    edge_reservations = {}

    def astar_with_reservations(start, goal, agent_name):
        """A* pathfinding avoiding reserved space-time locations"""
        sx, sy = start
        gx, gy = goal

        # State: (f, g, t, x, y, path)
        heap = [(0, 0, 0, sx, sy, [])]
        visited = set()

        while heap:
            f, g, t, x, y, path = heapq.heappop(heap)

            state = (t, x, y)
            if state in visited:
                continue
            visited.add(state)

            curr_path = path + [[x, y]]

            # Reached goal
            if x == gx and y == gy:
                return curr_path

            # Try 4-connected moves + wait
            for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]:
                nx, ny = x + dx, y + dy
                nt = t + 1

                if not is_valid(nx, ny):
                    continue

                # Check vertex conflict
                if (nx, ny, nt) in vertex_reservations:
                    continue

                # Check edge conflict (swap)
                edge = ((x, y), (nx, ny), nt)
                reverse_edge = ((nx, ny), (x, y), nt)
                if edge in edge_reservations or reverse_edge in edge_reservations:
                    continue

                if (nt, nx, ny) not in visited:
                    h = abs(nx - gx) + abs(ny - gy)
                    heapq.heappush(heap, (g + 1 + h, g + 1, nt, nx, ny, curr_path))

        # Fallback: return start position if no path found
        return [[sx, sy]]

    def reserve_path(path, agent_name):
        """Reserve space-time locations for a path"""
        for t, pos in enumerate(path):
            x, y = pos
            vertex_reservations[(x, y, t)] = agent_name

            if t > 0:
                prev_x, prev_y = path[t - 1]
                edge = ((prev_x, prev_y), (x, y), t)
                edge_reservations[edge] = agent_name

        # Reserve goal for all future timesteps
        if path:
            gx, gy = path[-1]
            for future_t in range(len(path), len(path) + 100):
                vertex_reservations[(gx, gy, future_t)] = agent_name

    # Prioritized planning: plan agents in order
    solution = {}
    for agent in agents:
        path = astar_with_reservations(agent['start'], agent['goal'], agent['name'])
        solution[agent['name']] = path
        reserve_path(path, agent['name'])

    return solution
# EVOLVE-BLOCK-END
