# Circle Packing Example for SysEvolve

This example demonstrates how to use SysEvolve to evolve circle packing algorithms. The goal is to find an arrangement of 26 circles in a unit square that maximizes the sum of their radii.

## Problem Description

The circle packing problem involves placing n circles of varying sizes inside a unit square such that:
1. No circles overlap
2. All circles are completely contained within the square
3. The sum of all circle radii is maximized

For n=26, the AlphaEvolve paper achieved a sum of 2.635.

## Files

- `initial_program.py`: The starting program that implements a basic circle packing constructor
- `evaluator.py`: Evaluates programs by running them and checking the sum of radii
- `config.yaml`: Configuration file for SysEvolve
- `requirements.txt`: Python dependencies

## How It Works

The initial program uses a constructor-based approach:
1. Places circles in a structured pattern (center + two rings)
2. Computes maximum valid radii for each position
3. Ensures no overlaps and all circles stay within the unit square

The evaluator:
1. Runs the program and captures the output
2. Validates that the solution is geometrically correct
3. Calculates a score based on how close the sum of radii is to the target (2.635)

## Running the Example

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

3. Run SysEvolve:
   ```bash
   python -m sysevolve.cli --config config.yaml --evaluator evaluator.py --initial-program initial_program.py
   ```

## Expected Results

The initial program should achieve a sum of radii around 1.5-2.0. Through evolution, SysEvolve should improve this towards the target of 2.635.

## Configuration

The `config.yaml` file contains:
- LLM settings (model, temperature, etc.)
- Evolution parameters (population size, iterations)
- Evaluation settings (timeout, cascade evaluation)
- System message for the LLM

You can modify these settings to experiment with different approaches.

## Cascade Evaluation

This example supports cascade evaluation with two stages:
- Stage 1: Quick validation with shorter timeout
- Stage 2: Full evaluation with complete validation

This helps SysEvolve focus on promising candidates and avoid wasting time on invalid solutions.
