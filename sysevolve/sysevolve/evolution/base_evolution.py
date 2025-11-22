"""
Base evolution method - current SysEvolve behavior
"""

from typing import Any, Dict, List

from sysevolve.database import Program, SimpleDatabase
from .base import BaseEvolutionMethod


class BaseEvolutionMethod(BaseEvolutionMethod):
    """
    Base evolution method that provides current SysEvolve behavior.
    
    This method includes elite programs for inspiration and maintains
    the current evolution context.
    """
    
    def get_evolution_context(
        self,
        database: SimpleDatabase,
        parent: Program,
        iteration: int,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Get evolution context using current SysEvolve behavior.
        
        Returns top programs and random programs for inspiration and basic evolution history.
        """
        # Get config values for number of programs to include
        config = database.config
        num_top = getattr(config.prompt, 'num_top_programs', 2)
        num_random = getattr(config.prompt, 'num_random_programs', 5)
        
        # Get top programs for inspiration
        top_programs = database.get_top_programs(num_top)
        
        # Get random programs for diversity
        random_programs = database.sample_random_programs(num_random)
        
        # Convert to the format expected by prompt sampler
        previous_programs = []
        top_programs_dict = [p.to_dict() for p in top_programs]
        inspirations = [p.to_dict() for p in top_programs + random_programs]
        
        # Simple evolution history (top programs)
        evolution_history = self._format_simple_evolution_history(top_programs)
        
        return {
            "previous_programs": previous_programs,
            "top_programs": top_programs_dict,
            "inspirations": inspirations,
            "evolution_history": evolution_history,
        }
    
    def should_include_evolution_history(self) -> bool:
        """Base evolution includes basic evolution history."""
        return True
    
    def get_method_name(self) -> str:
        """Get the method name."""
        return "base"
    
    def _format_simple_evolution_history(self, top_programs: List[Program]) -> str:
        """
        Format a simple evolution history from top programs.
        
        Args:
            top_programs: List of top programs
            
        Returns:
            Formatted evolution history string
        """
        if not top_programs:
            return "No previous programs available for reference."
        
        history_parts = ["## Previous Successful Programs\n"]
        
        for i, program in enumerate(top_programs):
            metrics_str = ", ".join([
                f"{name}: {value:.4f}" if isinstance(value, (int, float)) else f"{name}: {value}"
                for name, value in program.metrics.items()
            ])
            
            history_parts.append(
                f"### Program {i + 1} (Score: {program.score:.4f})\n"
                f"**Metrics:** {metrics_str}\n"
                f"```python\n{program.code}\n```\n"
            )
        
        return "\n".join(history_parts)
