"""
Factory for creating evolution method instances
"""

from typing import Any

from .base import BaseEvolutionMethod
from .base_evolution import BaseEvolutionMethod as BaseEvolution
from .none_evolution import NoneEvolutionMethod


def create_evolution_method(method_name: str, config: Any) -> BaseEvolutionMethod:
    """
    Create an evolution method instance based on the method name.
    
    Args:
        method_name: Name of the evolution method ("base", "none")
        config: Configuration object
        
    Returns:
        Evolution method instance
        
    Raises:
        ValueError: If the method name is not supported
    """
    method_name = method_name.lower()
    
    if method_name == "base":
        return BaseEvolution(config)
    elif method_name == "none":
        return NoneEvolutionMethod(config)
    else:
        raise ValueError(f"Unsupported evolution method: {method_name}. Supported methods: base, none")


def get_supported_methods() -> list[str]:
    """
    Get list of supported evolution method names.
    
    Returns:
        List of supported method names
    """
    return ["base", "none"]
