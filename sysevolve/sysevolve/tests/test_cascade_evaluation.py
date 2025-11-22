"""
Test script to demonstrate cascade evaluation functionality
"""

import asyncio
import os
import sys

# Add the parent directory to the path so we can import sysevolve
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sysevolve.evaluator import SimpleEvaluator
from sysevolve.config import SimpleConfig

async def test_cascade_evaluation():
    """Test the cascade evaluation functionality"""
    
    # Create a config with cascade evaluation enabled
    config = SimpleConfig(
        cascade_evaluation=True,
        cascade_thresholds=[0.5, 0.7],
        timeout=30,
        max_retries=2
    )
    
    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to the cascade evaluator
    evaluator_file = os.path.join(script_dir, "..", "example", "example_cascade_evaluator.py")
    
    # Path to the test program
    program_file = os.path.join(script_dir, "..", "example", "example_program.py")
    
    # Create the evaluator
    evaluator = SimpleEvaluator(evaluator_file, config)
    
    # Read the test program
    with open(program_file, 'r') as f:
        program_code = f.read()
    
    print("Testing cascade evaluation...")
    print(f"Evaluator: {evaluator_file}")
    print(f"Program: {program_file}")
    print(f"Config: cascade_evaluation={config.cascade_evaluation}, thresholds={config.cascade_thresholds}")
    print("-" * 50)
    
    # Evaluate the program
    result = await evaluator.evaluate_program(program_code, "test_program_1")
    
    print("Evaluation Result:")
    print(f"Metrics: {result}")
    
    # Check for artifacts
    artifacts = evaluator.get_pending_artifacts("test_program_1")
    if artifacts:
        print(f"Artifacts: {artifacts}")
    
    print("-" * 50)
    
    # Test with cascade evaluation disabled
    print("Testing direct evaluation (cascade disabled)...")
    config.cascade_evaluation = False
    evaluator_direct = SimpleEvaluator(evaluator_file, config)
    
    result_direct = await evaluator_direct.evaluate_program(program_code, "test_program_2")
    
    print("Direct Evaluation Result:")
    print(f"Metrics: {result_direct}")
    
    print("-" * 50)
    print("Test completed!")

if __name__ == "__main__":
    asyncio.run(test_cascade_evaluation())
