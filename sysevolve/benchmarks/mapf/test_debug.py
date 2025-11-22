#!/usr/bin/env python3
"""
Debug script to test the evaluator manually
"""
import sys
sys.path.append('/Users/oliver/Code/sysevolve')

from benchmarks.mapf.evaluator import evaluate

result = evaluate('/Users/oliver/Code/sysevolve/benchmarks/mapf/initial_program.py')

print("Evaluation Result:")
print(f"Score: {result.metrics['score']}")
print(f"Time Taken: {result.metrics['time_taken']}")
print(f"Combined Score: {result.metrics['combined_score']}")
print(f"\nArtifacts: {result.artifacts}")
