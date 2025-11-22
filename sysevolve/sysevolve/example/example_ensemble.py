#!/usr/bin/env python3
"""
Example showing how to use SysEvolve with LLM ensemble
"""

import asyncio
import os
import sys
from sysevolve import SysEvolve
from sysevolve.config import SimpleConfig, LLMModelConfig


async def test_ensemble():
    """Test SysEvolve with an LLM ensemble"""
    
    # Check if API key is available
    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. This test will fail without a valid API key.")
        print("Set your API key with: export OPENAI_API_KEY='your-key-here'")
        return False
    
    # Create ensemble with multiple models
    models = [
        LLMModelConfig(
            name="gpt-4o-mini",
            weight=0.7,
            temperature=0.7
        ),
        LLMModelConfig(
            name="gpt-4o",
            weight=0.3,
            temperature=0.5
        )
    ]
    
    # Create config
    config = SimpleConfig(
        max_iterations=3,  # Just a few iterations for testing
        population_size=5,
        models=models
    )
    
    try:
        # Initialize SysEvolve
        sysevolve = SysEvolve(
            initial_program_path="sysevolve/example/example_initial_program.py",
            evaluation_file="sysevolve/example/example_evaluator.py",
            config=config
        )
        
        print("Starting SysEvolve with LLM ensemble test...")
        print(f"Models: {[m.name for m in models]}")
        print(f"Weights: {[m.weight for m in models]}")
        
        # Run evolution
        best_program = await sysevolve.run()
        
        if best_program:
            print(f"\nEnsemble test completed successfully!")
            print(f"Best program score: {best_program.score:.4f}")
            print(f"Best program generation: {best_program.generation}")
            return True
        else:
            print("Ensemble test failed: No best program found")
            return False
            
    except Exception as e:
        print(f"Ensemble test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_ensemble())
    sys.exit(0 if success else 1)
