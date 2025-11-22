"""
None evolution method - no past programs, only initial program
"""

from typing import Any, Dict

from sysevolve.database import Program, SimpleDatabase
from .base import BaseEvolutionMethod


class NoneEvolutionMethod(BaseEvolutionMethod):
    """
    None evolution method that provides no past programs for context.
    
    This method only uses the initial program as input at each iteration,
    without any evolution history or past program context.
    """
    
    def get_evolution_context(
        self,
        database: SimpleDatabase,
        parent: Program,
        iteration: int,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Get evolution context with no past programs.
        
        Returns empty context to ensure no evolution history is used.
        """
        return {
            "previous_programs": [],
            "top_programs": [],
            "inspirations": [],
            "evolution_history": "",
        }
    
    def should_include_evolution_history(self) -> bool:
        """None evolution does not include evolution history."""
        return False
    
    def get_method_name(self) -> str:
        """Get the method name."""
        return "none"
