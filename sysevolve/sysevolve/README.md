# SysEvolve

A simplified version of OpenEvolve for evolutionary programming.

## Features

- Simple LLM-based code evolution
- Basic program evaluation
- Minimal configuration
- Easy to understand and modify

## Installation

```bash
pip install aiohttp openai
```

## Usage

### Basic Usage

```bash
python -m sysevolve.cli initial_program.py evaluator.py --iterations 50
```

### Example

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-api-key-here"

# Run evolution on the example
python -m sysevolve.cli example/example_initial_program.py example/example_evaluator.py --iterations 20
```

## Configuration

You can customize the evolution process with command-line arguments:

- `--iterations`: Maximum number of iterations (default: 100)
- `--population`: Population size (default: 50)
- `--model`: Primary LLM model to use (default: gpt-4o-mini)
- `--secondary-model`: Secondary LLM model for ensemble
- `--primary-weight`: Weight for primary model in ensemble (default: 0.8)
- `--secondary-weight`: Weight for secondary model in ensemble (default: 0.2)
- `--api-base`: API base URL (default: https://api.openai.com/v1)
- `--log-level`: Logging level (default: INFO)
- `--evolution-method`: Evolution method to use - "base" or "none" (default: base)
- `--diff-based`: Enable diff-based evolution instead of full rewrite

### Evolution Methods

SysEvolve supports different evolution methods that control how the LLM generates new programs:

#### Full Rewrite vs Diff-Based Evolution

SysEvolve supports two modes of code evolution:

1. **Full Rewrite (default)**: The LLM rewrites the entire program from scratch
2. **Diff-Based Evolution**: The LLM suggests targeted changes using the SEARCH/REPLACE diff format

To enable diff-based evolution, use the `--diff-based` flag:

```bash
python -m sysevolve.cli program.py evaluator.py --diff-based
```

Or set it in your configuration file:

```yaml
diff_based_evolution: true
```

In diff-based mode, the LLM will suggest changes like this:

```
<<<<<<< SEARCH
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
=======
def fibonacci(n):
    if n <= 1:
        return n
    # Use memoization for better performance
    memo = {}
    def fib_memo(n):
        if n in memo:
            return memo[n]
        if n <= 1:
            return n
        memo[n] = fib_memo(n-1) + fib_memo(n-2)
        return memo[n]
    return fib_memo(n)
>>>>>>> REPLACE
```

This approach allows for more targeted improvements and better preservation of working code.

#### Base Evolution Method (default)
- **Method**: `evolution_method: "base"`
- **Behavior**: Includes elite programs for inspiration and basic evolution history
- **Use case**: Standard evolution with learning from past successful programs

#### None Evolution Method
- **Method**: `evolution_method: "none"`
- **Behavior**: No past programs added, only initial program is inputted at each iteration
- **Use case**: Pure generation without evolution context, useful for testing baseline performance

#### Configuration Example

```yaml
# config.yaml
evolution_method: "base"  # or "none"
max_iterations: 50
population_size: 20
api_key: "${OPENAI_API_KEY}"
model: "gpt-4o-mini"
```

You can also use command-line arguments to override the config file settings:

```bash
# Use base evolution method (default)
python -m sysevolve.cli program.py evaluator.py --evolution-method base

# Use none evolution method (no past programs)
python -m sysevolve.cli program.py evaluator.py --evolution-method none
```

## Program Structure

### Initial Program

Your initial program should be a Python file that can be executed. For example:

```python
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

def main():
    result = fibonacci(10)
    print(f"Fibonacci(10) = {result}")
    return result

if __name__ == "__main__":
    main()
```

### Evaluator

Your evaluator should be a Python file with an `evaluate` function that takes a program file path and returns a dictionary of metrics:

```python
def evaluate(program_file):
    # Run the program and measure performance
    # Return a dictionary with at least a 'combined_score' key
    return {"combined_score": 85.5, "execution_time": 0.1}
```

## Output

The best program will be saved to `sysevolve_output/best_program.py` along with information about its performance.

## LLM Ensemble Support

SysEvolve now supports LLM ensembles with multiple models:

```bash
# Use a single model
python -m sysevolve.cli program.py evaluator.py --model gpt-4o

# Use an ensemble with two models
python -m sysevolve.cli program.py evaluator.py \
    --model gpt-4o --primary-weight 0.7 \
    --secondary-model gpt-4o-mini --secondary-weight 0.3
```

The ensemble will randomly select models based on their weights for each generation, providing diversity in the evolution process.

## Differences from OpenEvolve

SysEvolve is a simplified version that removes many advanced features:

- No complex database with MAP-Elites
- No artifact handling
- No island-based evolution

However, it now includes:
- **LLM Ensemble Support**: Use multiple models with weighted selection
- **Full OpenAI API Support**: All OpenAI models including o-series and GPT-5
- **Advanced LLM Features**: Temperature, top_p, seed, retries, timeouts

This makes it much easier to understand and modify while still providing powerful LLM capabilities.
