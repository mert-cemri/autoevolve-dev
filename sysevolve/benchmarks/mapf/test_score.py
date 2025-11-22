import sys
import time
sys.path.insert(0, '/Users/oliver/Code/sysevolve')

from evaluator import evaluate

print("Testing evaluation with 50 agents, 60s timeout, 3 scenarios...")
start = time.time()
result = evaluate("initial_program.py")
elapsed = time.time() - start

print(f"\nCompleted in {elapsed:.1f}s")
print(f"\nMetrics:")
print(f"  Score: {result.metrics['score']}")
print(f"  Time taken: {result.metrics['time_taken']}")
print(f"\nArtifacts:")
print(f"  Problems attempted: {result.artifacts['total_problems_attempted']}")
print(f"  Problems solved: {result.artifacts['total_problems_solved']}")
print(f"  Problems timeout: {result.artifacts['total_problems_timeout']}")
print(f"  Success rate: {result.artifacts['success_rate']}")
print(f"  Avg optimality: {result.artifacts['avg_optimality']}")
print(f"\nScenario results:")
for sr in result.artifacts['scenario_results']:
    print(f"  - {sr}")
