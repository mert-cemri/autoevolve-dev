"""
Simple command-line interface for SysEvolve
"""

import argparse
import asyncio
import logging
import os
import sys

from sysevolve import SysEvolve
from sysevolve.config import SimpleConfig, LLMModelConfig, load_config


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="SysEvolve - Simple evolutionary programming")
    
    parser.add_argument("initial_program", help="Path to the initial program file")
    parser.add_argument("evaluation_file", help="Path to the evaluation file containing an 'evaluate' function")
    
    parser.add_argument("--config", "-c", default=None, help="Path to configuration file (YAML)")

    parser.add_argument("--iterations", "-i", type=int, default=None, 
                       help="Maximum number of iterations (overrides config)")
    parser.add_argument("--population", "-p", type=int, default=50,
                       help="Population size (default: 50)")
    parser.add_argument("--model", "-m", default=None,
                       help="Primary LLM model to use (overrides config)")
    parser.add_argument("--secondary-model", default=None,
                       help="Secondary LLM model for ensemble")
    parser.add_argument("--primary-weight", type=float, default=None,
                       help="Weight for primary model in ensemble (overrides config)")
    parser.add_argument("--secondary-weight", type=float, default=None,
                       help="Weight for secondary model in ensemble (overrides config)")
    parser.add_argument("--api-base", default=None,
                       help="API base URL (overrides config)")
    parser.add_argument("--log-level", "-l", default=None,
                       choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                       help="Logging level (overrides config)")
    parser.add_argument("--checkpoint", help="Path to checkpoint directory to resume from", default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                       help="Checkpoint interval (overrides config)")
    parser.add_argument("--output", "-o", help="Output directory for results", default=None)
    parser.add_argument("--disable-checkpoints", action="store_true",
                       help="Disable checkpoint saving")
    parser.add_argument("--evolution-method", choices=["base", "none"], default=None,
                       help="Evolution method to use (overrides config)")
    parser.add_argument("--diff-based", action="store_true",
                       help="Enable diff-based evolution instead of full rewrite")
    
    return parser.parse_args()


async def main_async():
    """Main asynchronous entry point"""
    args = parse_args()
    
    # Check if files exist
    if not os.path.exists(args.initial_program):
        print(f"Error: Initial program file '{args.initial_program}' not found")
        return 1
    
    if not os.path.exists(args.evaluation_file):
        print(f"Error: Evaluation file '{args.evaluation_file}' not found")
        return 1
    
    # Load base config (YAML or defaults)
    config = load_config(args.config)

    # Apply CLI overrides if provided
    if args.iterations is not None:
        config.max_iterations = args.iterations
    if args.population is not None:
        config.population_size = args.population
    if args.model:
        config.model = args.model
        # also align first model entry if exists
        if config.llm.models:
            config.llm.models[0].name = args.model
    if args.api_base:
        config.api_base = args.api_base
        for m in config.llm.models + config.llm.evaluator_models:
            m.api_base = args.api_base
    if args.log_level:
        config.log_level = args.log_level
    if args.checkpoint_interval is not None:
        config.checkpoint_interval = args.checkpoint_interval
    if args.disable_checkpoints:
        config.enable_checkpoints = False
    if args.output:
        config.output_dir = args.output
    if args.evolution_method:
        config.evolution_method = args.evolution_method
    if args.diff_based:
        config.diff_based_evolution = True
    if args.primary_weight is not None:
        if not config.llm.models:
            config.llm.models = [LLMModelConfig(name=config.model, weight=args.primary_weight, api_base=config.api_base)]
        else:
            config.llm.models[0].weight = args.primary_weight
    if args.secondary_model:
        if len(config.llm.models) < 2:
            config.llm.models.append(LLMModelConfig(name=args.secondary_model, weight=args.secondary_weight or 0.2, api_base=config.api_base))
        else:
            config.llm.models[1].name = args.secondary_model
            if args.secondary_weight is not None:
                config.llm.models[1].weight = args.secondary_weight
    
    try:
        # Initialize SysEvolve
        sysevolve = SysEvolve(
            initial_program_path=args.initial_program,
            evaluation_file=args.evaluation_file,
            config=config,
            output_dir=args.output
        )

        # Override root logger level if specified (mirror OpenEvolve behavior)
        if args.log_level:
            logging.getLogger().setLevel(getattr(logging, args.log_level))
        
        # Load from checkpoint if specified
        if args.checkpoint:
            if not os.path.exists(args.checkpoint):
                print(f"Error: Checkpoint directory '{args.checkpoint}' not found")
                return 1
            print(f"Loading checkpoint from {args.checkpoint}")
            sysevolve.database.load(args.checkpoint)
            print(f"Checkpoint loaded successfully (iteration {sysevolve.database.last_iteration})")
        
        # Run evolution
        best_program = await sysevolve.run(checkpoint_path=args.checkpoint)
        
        if best_program:
            print(f"\nEvolution complete!")
            print(f"Best program metrics:")
            # Print metrics like OpenEvolve (numbers as floats, others raw)
            for name, value in best_program.metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {name}: {value:.4f}")
                else:
                    print(f"  {name}: {value}")
            print(f"Best program saved to {sysevolve.output_dir}/best/best_program.py")
            
            # Show checkpoint information
            if config.enable_checkpoints:
                checkpoint_dir = os.path.join(sysevolve.output_dir, "checkpoints")
                if os.path.exists(checkpoint_dir):
                    checkpoints = [
                        os.path.join(checkpoint_dir, d)
                        for d in os.listdir(checkpoint_dir)
                        if os.path.isdir(os.path.join(checkpoint_dir, d))
                    ]
                    if checkpoints:
                        latest_checkpoint = sorted(
                            checkpoints, key=lambda x: int(x.split("_")[-1]) if "_" in x else 0
                        )[-1]
                        print(f"Latest checkpoint: {latest_checkpoint}")
        else:
            print("No valid programs found during evolution")
            return 1
        
        return 0
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


def main():
    """Main entry point"""
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
