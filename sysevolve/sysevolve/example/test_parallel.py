#!/usr/bin/env python3
"""
Test script for parallel execution in SysEvolve
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Add the parent directory to the path so we can import sysevolve
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sysevolve.config import load_config
from sysevolve.controller import SysEvolve


async def test_parallel_execution():
    """Test parallel execution with none_evolution method"""
    
    # Create a simple initial program
    initial_program = '''
def fibonacci(n):
    """Calculate the nth Fibonacci number"""
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# EVOLVE-BLOCK-START
def optimized_fibonacci(n):
    """Optimized Fibonacci calculation"""
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
# EVOLVE-BLOCK-END
'''
    
    # Create a simple evaluator
    evaluator_code = '''
import time

def evaluate_program(code, program_id):
    """Evaluate the program by running it and measuring performance"""
    try:
        # Execute the code
        exec(code, globals())
        
        # Test the function
        start_time = time.time()
        result = optimized_fibonacci(30)
        end_time = time.time()
        
        execution_time = end_time - start_time
        
        # Score based on execution time (lower is better)
        score = max(0, 1.0 - execution_time)
        
        return {
            "execution_time": execution_time,
            "result": result,
            "combined_score": score
        }
    except Exception as e:
        return {
            "error": str(e),
            "combined_score": 0.0
        }
'''
    
    # Create temporary files
    with tempfile.TemporaryDirectory() as temp_dir:
        initial_program_path = os.path.join(temp_dir, "initial_program.py")
        evaluator_path = os.path.join(temp_dir, "evaluator.py")
        config_path = os.path.join(temp_dir, "config.yaml")
        
        # Write files
        with open(initial_program_path, 'w') as f:
            f.write(initial_program)
        
        with open(evaluator_path, 'w') as f:
            f.write(evaluator_code)
        
        # Create config content
        config_content = f'''
max_iterations: 5
checkpoint_interval: 2
log_level: "INFO"
evolution_method: "none"
language: "python"
diff_based_evolution: false
max_code_length: 30000

enable_checkpoints: true
log_prompts: true

# Parallel execution settings
enable_parallel: true
parallel_evaluations: 2  # Use 2 parallel workers for testing

llm:
  temperature: 0.7
  max_tokens: 30000
  top_p: 0.95
  timeout: 60
  retries: 3
  retry_delay: 5
  models:
    - name: "gpt-4o-mini"
      weight: 1.0
      api_base: "https://api.openai.com/v1"
      api_key: {os.environ.get("OPENAI_API_KEY", "test-key")}

population_size: 10
elite_ratio: 0.2

timeout: 30
max_retries: 2
cascade_evaluation: true
use_llm_feedback: false
llm_feedback_weight: 0.1

system_message: |
  You are an expert programmer. Your task is to improve the given function.
  Only change code within EVOLVE-BLOCK-START and EVOLVE-BLOCK-END.
  
  The function should be optimized for performance and correctness.
'''
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        # Load config
        config = load_config(config_path)
        
        # Create SysEvolve instance
        sysevolve = SysEvolve(
            initial_program_path=initial_program_path,
            evaluation_file=evaluator_path,
            config=config,
            output_dir=os.path.join(temp_dir, "output")
        )
        
        print("Testing parallel execution with none_evolution method...")
        print(f"Config: enable_parallel={config.enable_parallel}, parallel_evaluations={config.parallel_evaluations}")
        print(f"Evolution method: {sysevolve.evolution_method.get_method_name()}")
        
        # Run evolution
        try:
            best_program = await sysevolve.run(max_iterations=5)
            
            if best_program:
                print(f"\\nEvolution completed successfully!")
                print(f"Best program ID: {best_program.id}")
                print(f"Best program metrics: {best_program.metrics}")
                print(f"Best program score: {best_program.score}")
            else:
                print("\\nEvolution completed but no best program found")
                
        except Exception as e:
            print(f"\\nError during evolution: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    # Check if API key is available
    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY environment variable not set")
        print("This test will use a dummy API key and may fail")
    
    asyncio.run(test_parallel_execution())
