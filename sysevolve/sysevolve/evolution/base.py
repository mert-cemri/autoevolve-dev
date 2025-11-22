"""
Base evolution method interface
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from sysevolve.database import Program, SimpleDatabase


class BaseEvolutionMethod(ABC):
    """
    Abstract base class for evolution methods.
    
    Evolution methods control how the LLM generates new programs by determining
    what context (past programs, top programs, inspirations) is provided to the LLM.
    """
    
    def __init__(self, config: Any):
        """
        Initialize the evolution method.
        
        Args:
            config: Configuration object containing evolution method settings
        """
        self.config = config
    
    @abstractmethod
    def get_evolution_context(
        self,
        database: SimpleDatabase,
        parent: Program,
        iteration: int,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Get the evolution context for building the prompt.
        
        Args:
            database: The program database
            parent: The parent program to evolve from
            iteration: Current iteration number
            **kwargs: Additional context parameters
            
        Returns:
            Dictionary containing context for prompt building:
            - previous_programs: List of previous program attempts
            - top_programs: List of top-performing programs
            - inspirations: List of inspiration programs
            - evolution_history: Formatted evolution history string
        """
        pass
    
    @abstractmethod
    def should_include_evolution_history(self) -> bool:
        """
        Whether this evolution method should include evolution history in prompts.
        
        Returns:
            True if evolution history should be included, False otherwise
        """
        pass
    
    @abstractmethod
    def get_method_name(self) -> str:
        """
        Get the name of this evolution method.
        
        Returns:
            String name of the evolution method
        """
        pass
