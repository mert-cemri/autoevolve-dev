#!/usr/bin/env python3
"""Test the evaluator directly on the initial program"""

import sys
import os

# Make sure we can import the evaluator
sys.path.insert(0, os.path.dirname(__file__))

from evaluator import evaluate

if __name__ == "__main__":
    program_path = os.path.join(os.path.dirname(__file__), "initial_program.py")
    print(f"Evaluating {program_path}...\n")

    result = evaluate(program_path)

    print("=" * 80)
    print("METRICS:")
    print("=" * 80)
    for key, value in result.metrics.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 80)
    print("ARTIFACTS:")
    print("=" * 80)
    for key, value in result.artifacts.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 80)
