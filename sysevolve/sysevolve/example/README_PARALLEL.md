# Parallel Execution in SysEvolve

SysEvolve now supports parallel execution for certain evolution methods, specifically the `none_evolution` method where iterations are independent and can run in parallel.

## How It Works

- **Parallel execution is only enabled for `none_evolution` method** because iterations are independent (no shared state between iterations)
- **Sequential execution is used for `base_evolution` method** because it uses evolution history and shared context
- **Process-based parallelism** is used to achieve true parallelism across multiple CPU cores

## Configuration

Add these settings to your config file:

```yaml
# Enable parallel execution
enable_parallel: true
parallel_evaluations: 4  # Number of parallel workers

# Use none_evolution method (required for parallel execution)
evolution_method: "none"

# Other settings...
max_iterations: 100
```

## Example Configuration

See `config_parallel_test.yaml` for a complete example configuration.

## When to Use Parallel Execution

### ✅ Use Parallel Execution When:
- Using `evolution_method: "none"`
- You have multiple CPU cores available
- LLM API calls are the bottleneck
- You want to maximize throughput

### ❌ Don't Use Parallel Execution When:
- Using `evolution_method: "base"` (uses evolution history)
- You have limited API rate limits
- You want to minimize API costs
- You need deterministic results

## Performance Benefits

With parallel execution, you can expect:
- **2-4x speedup** with 2-4 workers (depending on your hardware and API limits)
- **Better resource utilization** of multiple CPU cores
- **Reduced total evolution time** for large iteration counts

## Example Usage

```python
import asyncio
from sysevolve.config import load_config
from sysevolve.controller import SysEvolve

async def main():
    # Load config with parallel execution enabled
    config = load_config("config_parallel_test.yaml")
    
    # Create SysEvolve instance
    sysevolve = SysEvolve(
        initial_program_path="initial_program.py",
        evaluation_file="evaluator.py",
        config=config
    )
    
    # Run evolution (will automatically use parallel execution)
    best_program = await sysevolve.run(max_iterations=100)
    
    print(f"Best program: {best_program.id}")
    print(f"Metrics: {best_program.metrics}")

if __name__ == "__main__":
    asyncio.run(main())
```

## Testing

Run the test scripts to verify everything works:

```bash
# Test configuration loading
python sysevolve/example/test_config.py

# Test parallel execution (requires OPENAI_API_KEY)
python sysevolve/example/test_parallel.py
```

## Implementation Details

The parallel execution implementation:
- Uses `ProcessPoolExecutor` for true parallelism
- Each worker process has its own LLM ensemble and evaluator
- Database snapshots are serialized and sent to workers
- Results are collected and merged back into the main database
- Graceful shutdown is supported with signal handlers

## Limitations

- **Memory usage**: Each worker process loads its own copy of the LLM models
- **API rate limits**: Parallel execution may hit API rate limits faster
- **Complexity**: More complex than sequential execution
- **Debugging**: Harder to debug issues in parallel execution
