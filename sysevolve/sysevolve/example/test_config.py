#!/usr/bin/env python3
"""
Test script to verify parallel execution configuration
"""

import sys
from pathlib import Path

# Add the parent directory to the path so we can import sysevolve
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sysevolve.config import load_config


def test_parallel_config():
    """Test that parallel execution configuration is loaded correctly"""
    
    config_path = Path(__file__).parent / "config_parallel_test.yaml"
    
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        return False
    
    # Load config
    config = load_config(str(config_path))
    
    print("Testing parallel execution configuration...")
    print(f"enable_parallel: {config.enable_parallel}")
    print(f"parallel_evaluations: {config.parallel_evaluations}")
    print(f"evolution_method: {config.evolution_method}")
    print(f"max_iterations: {config.max_iterations}")
    
    # Verify parallel settings
    assert config.enable_parallel == True, "enable_parallel should be True"
    assert config.parallel_evaluations == 4, "parallel_evaluations should be 4"
    assert config.evolution_method == "none", "evolution_method should be 'none'"
    
    print("✅ Parallel execution configuration test passed!")
    return True


def test_sequential_config():
    """Test that sequential execution is used when parallel is disabled"""
    
    # Create a minimal config
    config_content = """
max_iterations: 10
evolution_method: "base"
enable_parallel: false
parallel_evaluations: 1
"""
    
    import tempfile
    import os
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(config_content)
        temp_config_path = f.name
    
    try:
        config = load_config(temp_config_path)
        
        print("\\nTesting sequential execution configuration...")
        print(f"enable_parallel: {config.enable_parallel}")
        print(f"parallel_evaluations: {config.parallel_evaluations}")
        print(f"evolution_method: {config.evolution_method}")
        
        # Verify sequential settings
        assert config.enable_parallel == False, "enable_parallel should be False"
        assert config.parallel_evaluations == 1, "parallel_evaluations should be 1"
        assert config.evolution_method == "base", "evolution_method should be 'base'"
        
        print("✅ Sequential execution configuration test passed!")
        return True
        
    finally:
        os.unlink(temp_config_path)


if __name__ == "__main__":
    print("Testing SysEvolve parallel execution configuration...")
    
    try:
        test_parallel_config()
        test_sequential_config()
        print("\\n🎉 All configuration tests passed!")
    except Exception as e:
        print(f"\\n❌ Configuration test failed: {e}")
        sys.exit(1)
