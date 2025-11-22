# Multi-Agent Path Finding (MAPF) Benchmark

A benchmark for evolutionary program synthesis targeting the multi-agent path finding problem using the OpenEvolve framework.

## The Multi-Agent Path Finding Problem

**Multi-Agent Path Finding (MAPF)** is a fundamental problem in robotics and AI planning. Given a graph (typically a 2D grid) and a set of agents, each with a start and goal location, the objective is to find collision-free paths for all agents such that:

1. Each agent reaches its goal from its start position
2. No two agents occupy the same location at the same time (**vertex conflict**)
3. No two agents swap positions between adjacent timesteps (**edge conflict**)
4. The sum of individual path costs is minimized

The problem is **NP-hard** for general graphs, and finding optimal solutions becomes computationally intractable as the number of agents increases. The challenge lies in coordinating multiple agents while balancing solution quality (path length) and computational efficiency.

### Applications

MAPF has numerous real-world applications:

- **Warehouse automation**: Coordinating hundreds of robots in fulfillment centers (Amazon, Ocado)
- **Airport ground operations**: Managing baggage handling vehicles and ground support equipment
- **Traffic management**: Coordinating autonomous vehicles at intersections
- **Video game AI**: Moving multiple game characters without collisions
- **Manufacturing**: Coordinating robotic arms and AGVs in factory floors
- **Drone swarms**: Planning coordinated flight paths for multiple UAVs

## Running the Benchmark

### From the benchmark directory:

```bash
cd benchmarks/mapf

# Run the evaluator directly on the initial program
python -c "from evaluator import evaluate; print(evaluate('initial_program.py'))"
```

### Run evolutionary synthesis (from project root):

```bash
cd /path/to/sysevolve

# Load environment variables and run OpenEvolve
set -a && source .env && set +a && \
python openevolve/openevolve-run.py \
  benchmarks/mapf/initial_program.py \
  benchmarks/mapf/evaluator.py \
  --config benchmarks/mapf/config.yaml \
  --iterations 50
```

The evolution process will:
- Start with the initial program (prioritized planning with space-time A*)
- Generate algorithmic variations using LLM-driven evolution
- Evaluate each program on MovingAI benchmark scenarios
- Optimize for both solution validity (collision-free paths) and optimality (minimizing total path cost)

### Evaluate the best evolved program:

```bash
cd benchmarks/mapf

# Run comprehensive evaluation on the best program
python eval_best_program.py
```

This will evaluate the best evolved program on all test scenarios and provide detailed optimality statistics.

## Test Cases

The benchmark uses the **MovingAI MAPF benchmark suite**, a standard benchmark for multi-agent pathfinding algorithms consisting of real-world video game maps with pre-computed optimal individual path lengths.

### Test Suite Configuration

**Important**: The full MovingAI benchmark suite is extremely large (hundreds of scenarios with up to 100+ agents each). To keep evaluation times reasonable during evolution, we use a **fractional test approach**:

- **Number of scenarios**: The evaluator samples **5 random scenarios** from the full suite (configured at `evaluator.py:55`)
- **Number of agents per scenario**: Each scenario is limited to **20 agents** (configured at `evaluator.py:408` and `eval_best_program.py:66`)
- The seed is fixed (`random.seed(42)`) for reproducibility during development

These parameters can be adjusted for final evaluation:
- Remove or modify the sampling at `evaluator.py:55` to test on more scenarios
- Increase the agent limit at `evaluator.py:408` to test with more agents per scenario

### Map Types

| Map Type | Description | Characteristics |
|----------|-------------|-----------------|
| **Berlin** | City street maps | Based on real Berlin street layouts with obstacles |
| **Boston** | City street maps | Based on real Boston street layouts |
| **Paris** | City street maps | Based on real Paris street layouts |
| **Random grids** | Procedurally generated | Random obstacle placement with varying densities |
| **Maze** | Structured mazes | Narrow corridors requiring careful coordination |
| **Room-based** | Building layouts | Rooms connected by corridors, chokepoint challenges |

### File Format

Test cases consist of two file types:

#### Map Files (`.map` format):
```
type octile
height 256
width 256
map
@@@@@@@@@@@@...
@@.............
@@.....@@@.....
...
```

- `@`, `O`, `T`, `W`: Obstacles (walls, trees, water)
- `.`, `G`: Passable terrain
- `S`: Swamp (passable but slower - treated as passable in this benchmark)

#### Scenario Files (`.scen` format):
```
version 1
27  Berlin_1_256.map  256  256  142  67  211  124  111.94112549
23  Berlin_1_256.map  256  256  224  134  147  122  93.14213562
```

Each line represents one agent (tab-separated):
- Bucket number (difficulty grouping)
- Map filename
- Map dimensions (width, height)
- Start coordinates (x, y)
- Goal coordinates (x, y)
- **Optimal individual path length** (pre-computed using optimal single-agent pathfinding)

The optimal path length is computed offline ignoring other agents - it represents the theoretical lower bound on what that agent could achieve if other agents didn't exist.

## Evaluation Metrics

The evaluator computes:

### Primary Metrics

- **Success rate**: Proportion of scenarios solved with valid, collision-free paths
- **Optimality ratio**: For each solved scenario: `optimal_cost / solution_cost`
  - `optimal_cost` = sum of individual optimal path lengths from scenario file
  - `solution_cost` = sum of actual path lengths in the solution
  - **1.0 (100%)** = optimal solution
  - **0.95 (95%)** = excellent (only 5% overhead)
  - **0.85 (85%)** = good (~18% overhead)
  - **< 0.75** = poor (>33% overhead)
- **Combined score**: `(problems_solved) × (average_optimality_ratio)`

### Validation Checks

Solutions must satisfy:
1. **Path validity**: Each agent starts at its start position and ends at its goal
2. **Movement constraints**: Agents can only move to adjacent cells (4-connected) or wait
3. **Obstacle avoidance**: No agent enters an impassable cell
4. **Vertex conflicts**: No two agents at the same location at the same time
5. **Edge conflicts**: No two agents swap positions between consecutive timesteps

## Known State-of-the-Art Approaches

### Single-Agent Planning Foundation

All MAPF algorithms build on efficient single-agent pathfinding:

1. **A\* Search**
   - Optimal shortest path with Manhattan distance heuristic
   - Foundation for most MAPF algorithms
   - Time: O(b^d) where b is branching factor, d is solution depth

### Optimal MAPF Algorithms

These guarantee optimal solutions but are computationally expensive:

1. **Conflict-Based Search (CBS)**
   - Two-level algorithm: high-level conflict resolution, low-level single-agent planning
   - Optimal and complete
   - Time: Exponential in number of agents, but practical for small-medium instances (≤20 agents)
   - State-of-the-art for optimal MAPF

2. **Enhanced CBS variants**
   - **ECBS**: Bounded sub-optimal CBS with configurable optimality bound
   - **ICBS**: Improved CBS with conflict selection strategies
   - **CBSH**: CBS with advanced heuristics
   - **MDD-SAT**: Multi-valued decision diagram encoding with SAT solving

3. **Operator Decomposition (OD)**
   - Converts MAPF to MIP (Mixed Integer Programming)
   - Optimal but limited to small instances

### Sub-Optimal (Scalable) Algorithms

These trade optimality for speed, handling larger agent counts:

1. **Prioritized Planning**
   - Plan agents sequentially in priority order
   - Each agent plans avoiding previously planned agents
   - Fast: O(n · A*) where n is number of agents
   - Solution quality depends heavily on agent ordering
   - Can handle 50+ agents in real-time

2. **Large Neighborhood Search (LNS)**
   - Iteratively replan subsets of agents
   - Uses CBS or prioritized planning as subroutine
   - Good balance of quality and scalability
   - Can handle 100+ agents

3. **Rule-Based Methods**
   - **WHCA\* (Windowed Hierarchical Cooperative A\*)**: Rolling horizon planning
   - **Push and Swap**: Based on graph properties
   - Fast but often poor solution quality

4. **Space-Time A\* with Constraints**
   - Plan in space-time graph with reserved locations
   - Used as subcomponent in prioritized planning
   - Efficient for individual agent planning with constraints

5. **Token Passing / Message Passing**
   - Decentralized coordination through communication
   - Each agent maintains local constraints
   - Good for distributed systems

### Advanced Techniques

1. **Meta-heuristics**
   - **Genetic algorithms**: Evolve agent orderings or priorities
   - **Simulated annealing**: Optimize complete solutions
   - **Ant colony optimization**: Pheromone-based path selection

2. **Learning-Based Methods**
   - **PRIMAL** (Policy for Reinforcement learning with Imitation and AugMentation Learning): End-to-end RL
   - **Graph Neural Networks**: Learn coordination patterns
   - **Imitation learning**: Learn from expert (CBS) solutions
   - Still emerging, not yet competitive with classical methods on benchmarks

### Performance Frontier

For MovingAI benchmarks:
- **≤ 10 agents**: CBS and variants find optimal solutions in seconds
- **10-30 agents**: ECBS with bounded sub-optimality is practical
- **30-100 agents**: Prioritized planning, LNS, or WHCA* required
- **100+ agents**: Decentralized or rule-based methods, significant quality degradation

Real-world systems (e.g., Amazon warehouses) use hybrid approaches: prioritized planning with local repair, dynamic re-planning, and task coordination at higher levels.

## Initial Program

The baseline (`initial_program.py`) implements **prioritized planning with space-time A\***:

1. **Agent ordering**: Plans agents in the order they appear in the input
2. **Space-time A\***: Each agent plans its path using A* in a space-time graph
3. **Reservation system**: Earlier agents reserve their space-time locations
4. **Conflict avoidance**: Later agents avoid reserved locations during planning

This approach is:
- **Complete**: Always finds a solution if one exists (with sufficient time horizon)
- **Fast**: Linear in number of agents, polynomial per agent
- **Sub-optimal**: Solution quality depends heavily on agent ordering
- **Reasonable baseline**: Typically achieves 70-90% optimality on sparse maps

The goal of evolution is to discover:
- Better agent ordering strategies (distance-based, conflict-based, etc.)
- More sophisticated planning techniques (LNS, iterative refinement)
- Hybrid approaches combining multiple strategies
- Problem-specific heuristics that outperform the baseline

## References

- [MovingAI MAPF Benchmark](https://movingai.com/benchmarks/mapf/index.html)
- [Conflict-Based Search (CBS)](https://www.aaai.org/ocs/index.php/AAAI/AAAI12/paper/view/5062) - Sharon et al., AAAI 2012
- [MAPF Survey](https://ojs.aaai.org/index.php/aimagazine/article/view/2662) - Stern et al., AI Magazine 2019
- [MAPF Wikipedia](https://en.wikipedia.org/wiki/Multi-agent_pathfinding)
- Ma, H., et al. (2019). "Multi-Agent Path Finding with Payload Transfers and the Package-Exchange Robot-Routing Problem." *AAAI Conference on Artificial Intelligence*.
- Cohen, L., et al. (2016). "Optimal and Bounded-Suboptimal Multi-Agent Motion Planning." *Symposium on Combinatorial Search (SoCS)*.
