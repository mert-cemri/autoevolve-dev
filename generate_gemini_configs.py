#!/usr/bin/env python3
"""
Generate vanilla and autoev Gemini configs for all examples.
Keeps all hyperparameters identical, only changes the system_message.
"""

import os
import yaml
from pathlib import Path

# Define base paths
REPO_ROOT = Path(__file__).parent
DEFAULT_CONFIGS = REPO_ROOT / "default_configs"
EXAMPLES_DIR = REPO_ROOT / "examples"

# Examples to process
EXAMPLES = [
    "circle_packing",
    "mlx_metal_kernel_opt",
    "signal_processing",
]

# Algotune examples
ALGOTUNE_EXAMPLES = [
    "algotune/affine_transform_2d",
    "algotune/convolve2d_full_fill",
    "algotune/eigenvectors_complex",
    "algotune/fft_cmplx_scipy_fftpack",
    "algotune/fft_convolution",
    "algotune/lu_factorization",
    "algotune/polynomial_real",
    "algotune/psd_cone_projection",
]

def load_yaml(filepath):
    """Load YAML file"""
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

def save_yaml(data, filepath):
    """Save YAML file with proper formatting"""
    with open(filepath, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, width=120)
    print(f"Created: {filepath}")

def extract_system_message(example_dir):
    """Extract system_message from existing config"""
    # Try different config file names
    config_paths = [
        example_dir / "config.yaml",
        example_dir / "config_phase_1.yaml",
        example_dir / "config_multi_child.yaml",
    ]

    for config_path in config_paths:
        if config_path.exists():
            config = load_yaml(config_path)
            if 'prompt' in config and 'system_message' in config['prompt']:
                return config['prompt']['system_message']

    raise ValueError(f"Could not find system_message in {example_dir}")

def create_configs_for_example(example_path, vanilla_template, autoev_template):
    """Create vanilla and autoev configs for a single example"""
    example_dir = EXAMPLES_DIR / example_path
    if not example_dir.exists():
        print(f"Skipping {example_path} - directory not found")
        return

    try:
        # Extract system message from existing config
        system_message = extract_system_message(example_dir)

        # Create vanilla config
        vanilla_config = vanilla_template.copy()
        if 'prompt' not in vanilla_config:
            vanilla_config['prompt'] = {}
        vanilla_config['prompt']['system_message'] = system_message
        vanilla_config['prompt']['num_top_programs'] = 3
        vanilla_config['prompt']['num_diverse_programs'] = 2
        vanilla_config['prompt']['use_template_stochasticity'] = True

        # Create autoev config
        autoev_config = autoev_template.copy()
        if 'prompt' not in autoev_config:
            autoev_config['prompt'] = {}
        autoev_config['prompt']['system_message'] = system_message
        autoev_config['prompt']['num_top_programs'] = 3
        autoev_config['prompt']['num_diverse_programs'] = 2
        autoev_config['prompt']['use_template_stochasticity'] = True

        # Save configs
        save_yaml(vanilla_config, example_dir / "config_vanilla_gemini.yaml")
        save_yaml(autoev_config, example_dir / "config_autoev_gemini.yaml")

    except Exception as e:
        print(f"Error processing {example_path}: {e}")

def main():
    """Main function to generate all configs"""
    # Load templates
    vanilla_template = load_yaml(DEFAULT_CONFIGS / "config-default-vanilla-gemini.yaml")
    autoev_template = load_yaml(DEFAULT_CONFIGS / "config-default-autoev-gemini.yaml")

    # Fix autoev template if it has placeholder
    if autoev_template.get('llm', {}).get('primary_model') == '####MODEL_NAME####':
        autoev_template['llm']['primary_model'] = 'gemini-3-pro-preview'
        autoev_template['llm']['api_base'] = 'https://generativelanguage.googleapis.com/v1beta/openai/'
        autoev_template['llm']['api_key'] = '${GEMINI_API_KEY}'

    print("=" * 60)
    print("Generating Gemini configs for all examples")
    print("=" * 60)

    # Process main examples
    print("\nProcessing main examples...")
    for example in EXAMPLES:
        print(f"\n{example}:")
        create_configs_for_example(example, vanilla_template, autoev_template)

    # Process algotune examples
    print("\nProcessing algotune examples...")
    for example in ALGOTUNE_EXAMPLES:
        print(f"\n{example}:")
        create_configs_for_example(example, vanilla_template, autoev_template)

    print("\n" + "=" * 60)
    print("Done! Generated configs for all examples")
    print("=" * 60)

if __name__ == "__main__":
    main()
