# SysEvolve

A system for evolutionary program synthesis and optimization.

## OpenEvolve Integration

This project uses [OpenEvolve](https://github.com/codelion/openevolve) as a git submodule for evolutionary program synthesis capabilities.

### Setup

To clone this repository with the OpenEvolve submodule:

```bash
git clone --recurse-submodules <repository-url>
```

If you've already cloned the repository without submodules:

```bash
git submodule update --init --recursive
```

### Benchmarks

The benchmarks are organized in the `/benchmarks` directory:

- `alebench/` - Alebench test cases
- `cant-be-late/` - Cant Be Late benchmark
- `txn-scheduling/` - Transaction scheduling problems
- `graph-coloring/` - Graph coloring problem benchmark

### Running OpenEvolve on Benchmarks

#### Prerequisites

1. Create a `.env` file in the project root (`/sysevolve`) with your OpenAI API key:
```bash
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

2. Each benchmark needs:
   - An initial program (`initial_program.py`)
   - An evaluator module (`evaluator.py`)
   - A configuration file (`config.yaml`)

#### Running from Project Root (Recommended)

Run OpenEvolve from the `/sysevolve` directory to automatically use the .env file:

```bash
# Load environment variables and run OpenEvolve
set -a && source .env && set +a && \
python openevolve/openevolve-run.py \
  benchmarks/graph-coloring/initial_program.py \
  benchmarks/graph-coloring/evaluator.py \
  --config benchmarks/graph-coloring/config.yaml \
  --iterations 50

# Or with custom output directory
set -a && source .env && set +a && \
python openevolve/openevolve-run.py \
  benchmarks/graph-coloring/initial_program.py \
  benchmarks/graph-coloring/evaluator.py \
  --config benchmarks/graph-coloring/config.yaml \
  --output benchmarks/graph-coloring/output \
  --iterations 100
```

The evolution process will:
- Start with the initial program
- Generate variations using the LLM
- Evaluate each program using your evaluator
- Save the best programs and checkpoints to the output directory

### Running Graph Coloring Benchmark Directly

To test the evaluator directly:

```bash
cd benchmarks/graph-coloring
python evaluator.py
```

### Dependencies

OpenEvolve is included as a submodule. Install it with its dependencies:

```bash
pip install -e openevolve/
```

## Contributing

Please ensure all benchmarks follow the consistent structure in the `/benchmarks` directory.
