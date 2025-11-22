"""
Integration test for evolution methods
"""

import pytest
from unittest.mock import Mock

from sysevolve.config import Config
from sysevolve.evolution.factory import create_evolution_method


def test_evolution_method_config_integration():
    """Test that evolution methods are properly integrated with the config system"""
    
    # Test base evolution method
    config = Config()
    config.evolution_method = "base"
    
    # Test that the evolution method can be created from config
    evolution_method = create_evolution_method(config.evolution_method, config)
    assert evolution_method.get_method_name() == "base"


def test_none_evolution_method_config_integration():
    """Test that none evolution method is properly integrated"""
    
    # Test none evolution method
    config = Config()
    config.evolution_method = "none"
    
    # Test that the evolution method can be created from config
    evolution_method = create_evolution_method(config.evolution_method, config)
    assert evolution_method.get_method_name() == "none"


if __name__ == "__main__":
    pytest.main([__file__])
