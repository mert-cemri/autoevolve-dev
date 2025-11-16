# OpenEvolve with Coach

## What is Coach?

Coach is an LLM-powered stagnation detection and hint generation system that helps OpenEvolve break through plateaus during evolution. When the system detects that the best program hasn't improved for several iterations, Coach analyzes the situation and generates actionable hints to guide the next attempts.

## How It Works

1. **Stagnancy Detection**: Monitors when the best program remains unchanged for `window` iterations
2. **Hint Generation**: When stagnation is detected, Coach uses an LLM to analyze:
   - The current best program code
   - Recent attempts and their outcomes
   - Task optimization goals (from `analyze_task_optimization.py`)
   - Patterns in failures and successes
3. **Hint Injection**: The generated hint is prepended to prompts for the next `hint_iters` submissions
4. **Auto-Clear**: Hints are automatically cleared when a new best program is found

## Components

### `coach_helpers.py`
Core logic for coach functionality:
- `generate_hint_simple()`: Generates LLM-based hints when stagnation is detected
- `log_coach_event()`: Logs coach events (hint generation, usage, clearing)
- Analyzes recent attempts, best program metrics, and optimization summaries
- Tracks hint outcomes to avoid repeating ineffective suggestions

### `analyze_task_optimization.py`
Pre-analysis script that determines what metrics matter for optimization:
- Reads `evaluator.py` and `config.yaml` from your task directory
- Uses LLM reasoning to identify:
  - Primary metric (what determines the best solution)
  - Metrics used in scoring vs. just logged
  - Task type (quality/performance/hybrid optimization)
  - Optimization priority
- Outputs `task_optimization_summary.json` to `openevolve_output/logs/`
- **Required**: Coach uses this summary to generate accurate hints

## Configuration

Add the `coach` section to your `config.yaml` to enable coach:

```yaml
coach:
  window: 10            # Iterations without improvement before triggering (default: 10)
  hint_iters: 3         # How many iterations to use the hint (default: 3)
  model: "gpt-5-mini"   # LLM model for hint generation (default: "gpt-5-mini")
```

**Note**: Coach is enabled by simply including the `coach` section. To disable coach, omit this section entirely.

### Configuration Parameters

- **`window`**: Number of iterations without a new best program before stagnation is detected (default: 10)
- **`hint_iters`**: Number of future submissions that will receive the generated hint (default: 3)
- **`model`**: LLM model to use for hint generation (default: "gpt-5-mini", should be a reasoning-capable model like `gpt-5` or `gpt-5-mini`)

## Usage

### Step 1: Run Task Analysis (Required)

Before running evolution, analyze your task to generate the optimization summary:

```bash
python -m openevolve.analyze_task_optimization <task_directory>
```

This creates `task_optimization_summary.json` in `openevolve_output/logs/` which Coach uses to understand what metrics matter.

### Step 2: Add Coach Config

Add the `coach` section to your `config.yaml`:

```yaml
coach:
  window: 10
  hint_iters: 3
  model: "gpt-5-mini"
```

### Step 3: Run Evolution

Run evolution as normal. Coach will automatically:
- Detect stagnation after `window` iterations without improvement
- Generate hints using the configured LLM model
- Inject hints into prompts for the next `hint_iters` submissions
- Clear hints when a new best program is found

## Example Config

```yaml
max_iterations: 100
log_level: "INFO"

llm:
  models:
    - name: "gpt-5"
      weight: 0.8
    - name: "gpt-5-mini"
      weight: 0.2

prompt:
  system_message: "Your task description here..."
  num_top_programs: 3

database:
  population_size: 60
  archive_size: 25

evaluator:
  timeout: 60
  parallel_evaluations: 4

# Coach configuration
coach:
  window: 10      # Trigger after 10 iterations without improvement
  hint_iters: 3   # Use hint for 3 future submissions
  model: "gpt-5-mini"
```

## How Hints Work

1. **Detection**: After `window` iterations without a new best program, stagnation is detected
2. **Analysis**: Coach analyzes:
   - Best program code and metrics
   - Recent attempts and their outcomes
   - Task optimization summary (from `analyze_task_optimization.py`)
   - Patterns in failures/successes
   - Recent hints to avoid repetition
3. **Generation**: LLM generates a specific, actionable hint (e.g., "Consider exploring scipy.optimize functions to potentially improve speedup")
4. **Injection**: Hint is prepended to prompts for the next `hint_iters` submissions
5. **Tracking**: Coach tracks which hints help vs. hurt to improve future suggestions
6. **Clearing**: When a new best program is found, the hint is cleared

## Output Files

Coach creates several log files in `openevolve_output/logs/`:

- **`coach_events.jsonl`**: Logs all coach events (hint generation, usage, clearing)
- **`coach_calls.jsonl`**: Detailed logs of LLM calls for hint generation (prompts, responses, tokens)
- **`task_optimization_summary.json`**: Generated by `analyze_task_optimization.py` - required for Coach

## Notes

- **Required**: Run `analyze_task_optimization.py` before evolution - Coach needs the optimization summary
- **Model**: Use a reasoning-capable model (e.g., `gpt-5`, `gpt-5-mini`) for best results
- **Cost**: Coach makes LLM calls only when stagnation is detected, not every iteration
- **Parallel Execution**: Hints are applied to the next `hint_iters` submissions (not specific iteration numbers) due to parallel execution

