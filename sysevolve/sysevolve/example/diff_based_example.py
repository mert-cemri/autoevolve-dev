#!/usr/bin/env python3
"""
Example demonstrating diff-based evolution in SysEvolve

This example shows how to use diff-based evolution instead of full rewrite.
The LLM will suggest targeted changes using the SEARCH/REPLACE diff format
instead of rewriting the entire program.
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Add the parent directory to the path so we can import sysevolve
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sysevolve import SysEvolve
from sysevolve.config import Config


def create_initial_program():
    """Create a simple initial program that can be optimized"""
    return '''def fibonacci(n):
    """Calculate the nth Fibonacci number using recursion"""
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

def main():
    """Main function to test the Fibonacci calculation"""
    result = fibonacci(10)
    print(f"Fibonacci(10) = {result}")
    return result

if __name__ == "__main__":
    main()
'''


def create_evaluator():
    """Create an evaluator that measures performance"""
    return '''import time
import sys
import os

def evaluate(program_file):
    """Evaluate the program's performance"""
    try:
        # Import and run the program
        sys.path.insert(0, os.path.dirname(program_file))
        module_name = os.path.splitext(os.path.basename(program_file))[0]
        
        # Measure execution time
        start_time = time.time()
        
        # Import and run the main function
        exec(open(program_file).read())
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Calculate a score (lower execution time is better)
        # For fibonacci(10), we expect it to be fast, so we penalize slow implementations
        score = max(0, 100 - execution_time * 1000)  # Convert to milliseconds and invert
        
        return {
            "combined_score": score,
            "execution_time": execution_time,
            "performance": "good" if execution_time < 0.01 else "needs_improvement"
        }
        
    except Exception as e:
        return {
            "combined_score": 0,
            "execution_time": float('inf'),
            "error": str(e)
        }
'''


async def run_diff_based_example():
    """Run the diff-based evolution example"""
    print("=== SysEvolve Diff-Based Evolution Example ===\\n")
    
    # Create temporary files
    with tempfile.TemporaryDirectory() as temp_dir:
        initial_program_path = os.path.join(temp_dir, "initial_program.py")
        evaluator_path = os.path.join(temp_dir, "evaluator.py")
        
        # Write the initial program and evaluator
        with open(initial_program_path, 'w') as f:
            f.write(create_initial_program())
        
        with open(evaluator_path, 'w') as f:
            f.write(create_evaluator())
        
        print("Created initial program:")
        print(create_initial_program())
        print("\\n" + "="*50 + "\\n")
        
        # Create configuration for diff-based evolution
        config = Config()
        config.diff_based_evolution = True  # Enable diff-based evolution
        config.max_iterations = 5  # Keep it short for the example
        config.population_size = 10
        config.log_level = "INFO"
        
        print("Configuration:")
        print(f"- Diff-based evolution: {config.diff_based_evolution}")
        print(f"- Max iterations: {config.max_iterations}")
        print(f"- Population size: {config.population_size}")
        print("\\n" + "="*50 + "\\n")
        
        # Initialize SysEvolve
        sysevolve = SysEvolve(
            initial_program_path=initial_program_path,
            evaluation_file=evaluator_path,
            config=config,
            output_dir=os.path.join(temp_dir, "output")
        )
        
        print("Starting diff-based evolution...\\n")
        
        # Run evolution
        best_program = await sysevolve.run(max_iterations=config.max_iterations)
        
        if best_program:
            print("\\n" + "="*50)
            print("EVOLUTION COMPLETED")
            print("="*50)
            print(f"Best program ID: {best_program.id}")
            print(f"Best score: {best_program.score:.4f}")
            print(f"Metrics: {best_program.metrics}")
            print("\\nBest program code:")
            print("-" * 30)
            print(best_program.code)
        else:
            print("No successful evolution found.")


if __name__ == "__main__":
    asyncio.run(run_diff_based_example())
