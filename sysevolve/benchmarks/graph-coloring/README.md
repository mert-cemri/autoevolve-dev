# Graph Coloring Benchmark

A benchmark for evolutionary program synthesis targeting the graph coloring problem using the OpenEvolve framework.

## The Graph Coloring Problem

The **graph coloring problem** is a classic NP-hard problem in combinatorial optimization. Given an undirected graph G = (V, E), the goal is to assign colors to each vertex such that:

1. No two adjacent vertices share the same color
2. The total number of distinct colors used is minimized

The **chromatic number** χ(G) is the minimum number of colors needed to properly color the graph. Finding the chromatic number is computationally hard for general graphs, and approximate solutions are typically sought for large instances.

### Applications

Graph coloring has numerous practical applications:
- **Scheduling**: Assigning time slots to tasks with conflicts
- **Register allocation**: Compiler optimization for register assignment
- **Frequency assignment**: Allocating radio frequencies to avoid interference
- **Map coloring**: Coloring geographical maps so adjacent regions differ
- **Sudoku**: A special case of graph coloring on a structured grid

## Running the Benchmark

### From the benchmark directory:

```bash
cd benchmarks/graph-coloring

# Run the evaluator directly on the initial program
python -c "from evaluator import evaluate; print(evaluate('initial_program.py'))"
```

### Run evolutionary synthesis (from project root) (sysevolve):

```bash
cd /path/to/sysevolve

# Load environment variables and run OpenEvolve
set -a && source .env && set +a && \
python openevolve/openevolve-run.py \
  benchmarks/graph-coloring/initial_program.py \
  benchmarks/graph-coloring/evaluator.py \
  --config benchmarks/graph-coloring/config.yaml \
  --iterations 50
```

The evolution process will:
- Start with the naive initial program (assigns each vertex a unique color)
- Generate algorithmic variations using LLM-driven evolution
- Evaluate each program on the DIMACS benchmark suite
- Optimize for both validity (no adjacent vertices with same color) and optimality (fewer colors)

## Test Cases

The benchmark uses **DIMACS graph coloring instances**, a standard benchmark suite for graph coloring algorithms. These are real-world and synthetic graphs with known or estimated chromatic numbers.

### Test Instance Categories

| Category | Description | Characteristics |
|----------|-------------|-----------------|
| **DSJC** | Johnson graphs | Random graphs with known edge density (e.g., `dsjc500.5` = 500 vertices, ~0.5 edge density) |
| **DSJR** | Johnson graphs (register allocation) | Derived from register allocation problems |
| **LE450** | Leighton graphs | Based on Latin squares and geometric constructions |
| **Flat** | Flat graphs | Graphs where χ(G) equals the size of the maximum clique |
| **R** | Random graphs | Erdős-Rényi random graphs with varying edge densities |
| **C** | Large random graphs | Large-scale random instances (2000-4000 vertices) |
| **Latin Square** | Structured graphs | Based on Latin square designs |

### File Format

Test cases use the **DIMACS graph format**:

```
c best k 25              ← Known optimal or best-known chromatic number
c chi 25                 ← Alternative format for chromatic number
p edge 450 17343         ← Problem line: 450 vertices, 17343 edges
e 1 210                  ← Edge between vertex 1 and vertex 210
e 1 85                   ← Edge between vertex 1 and vertex 85
...
```

Each test case includes metadata about the optimal or best-known number of colors needed, allowing the evaluator to score solutions based on how close they get to the known bounds.

## Evaluation Metrics

The evaluator computes:
- **Validity score**: Proportion of test cases with valid colorings (no adjacent vertices share colors)
- **Optimality score**: How close the solution is to the known optimal/best-known chromatic number
- **Combined score**: `(validity_score × optimality_score)^1.5` - heavily penalizes invalid solutions

## Known State-of-the-Art Approaches

### Classic Heuristics

1. **Greedy Sequential Coloring**
   - Simple O(V²) algorithm: order vertices, assign each the smallest available color
   - Poor worst-case performance but fast

2. **DSATUR (Degree of Saturation)**
   - Order vertices dynamically by saturation degree (number of distinct colors in neighborhood)
   - Typically achieves better results than naive greedy
   - Still polynomial time: O(V²)

3. **Welsh-Powell Algorithm**
   - Order vertices by degree (highest first), then apply greedy coloring
   - Good for graphs with high-degree vertices

### Modern Metaheuristics

1. **Tabu Search** (TABUCOL)
   - State-of-the-art for many DIMACS instances
   - Uses local search with tabu list to avoid cycling
   - Can find optimal or near-optimal solutions but requires significant computation

2. **Simulated Annealing**
   - Probabilistic optimization technique
   - Can escape local minima through controlled random moves

3. **Evolutionary Algorithms**
   - Genetic algorithms with specialized crossover and mutation operators
   - Hybrid approaches combining local search with evolution
   - Memetic algorithms (evolutionary + local search)

4. **Ant Colony Optimization (ACO)**
   - Inspired by ant foraging behavior
   - Builds solutions incrementally with pheromone-guided probabilistic choices

### Exact Algorithms (for smaller instances)

- **Branch-and-bound** with sophisticated pruning
- **Integer Linear Programming (ILP)** formulations
- **SAT-based approaches** encoding coloring as satisfiability

### Performance Frontier

For the DIMACS benchmark suite:
- **Small instances** (< 100 vertices): Exact algorithms can often find χ(G) in reasonable time
- **Medium instances** (100-500 vertices): DSATUR + local refinement is competitive; metaheuristics can approach optimal
- **Large instances** (500+ vertices): Metaheuristics required; TABUCOL and hybrid genetic algorithms are competitive
- **Hardest instances**: Some DIMACS instances (e.g., `flat1000_76_0`, `dsjc1000.9`) remain open problems where the exact chromatic number is unknown

### Best-Known Results

For many DIMACS instances, the optimal chromatic number is known or strongly conjectured. The benchmark evaluator uses these values (stored as `c best k` in test files) to score solutions against the frontier of known results.

## Initial Program

The baseline (`initial_program.py`) is a naive implementation that assigns each vertex a unique color. This always produces a valid coloring but is maximally suboptimal (uses |V| colors instead of χ(G)). The goal of evolution is to discover better heuristics or metaheuristics that minimize colors used.

## References

- [DIMACS Graph Coloring Benchmarks](http://mat.gsia.cmu.edu/COLOR/instances.html)
- [Graph Coloring Problem - Wikipedia](https://en.wikipedia.org/wiki/Graph_coloring)
- Galinier, P., & Hao, J. K. (1999). Hybrid evolutionary algorithms for graph coloring. *Journal of Combinatorial Optimization*, 3(4), 379-397.
- Lewandowski, G., & Condon, A. (1996). Experiments with parallel graph coloring heuristics and applications of graph coloring. *Cliques, Coloring, and Satisfiability*, 309-334.
