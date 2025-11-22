#!/usr/bin/env python3
"""
Simple test script for SysEvolve
"""

import asyncio
import os
import sys

# Add the parent directory to the path so we can import sysevolve
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sysevolve import SysEvolve
from sysevolve.config import SimpleConfig


async def test_sysevolve():
    """Test SysEvolve with a simple example"""
    
    # Check if API key is available
    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. This test will fail without a valid API key.")
        print("Set your API key with: export OPENAI_API_KEY='your-key-here'")
        return False
    
    # Create config
    config = SimpleConfig(
        max_iterations=5,  # Just a few iterations for testing
        population_size=10,
        model="gpt-4o-mini"
    )
    
    try:
        # Initialize SysEvolve
        sysevolve = SysEvolve(
            initial_program_path="sysevolve/example/example_initial_program.py",
            evaluation_file="sysevolve/example/example_evaluator.py",
            config=config
        )
        
        print("Starting SysEvolve test...")
        print(f"Initial program: {sysevolve.initial_program_code[:100]}...")
        
        # Run evolution
        best_program = await sysevolve.run()
        
        if best_program:
            print(f"\nTest completed successfully!")
            print(f"Best program score: {best_program.score:.4f}")
            print(f"Best program generation: {best_program.generation}")
            return True
        else:
            print("Test failed: No best program found")
            return False
            
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_sysevolve())
    sys.exit(0 if success else 1)
