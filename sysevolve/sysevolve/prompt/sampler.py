"""
Prompt sampling for SysEvolve
"""

import logging
from typing import Any, Dict, List, Optional, Union

from sysevolve.prompt.templates import TemplateManager

logger = logging.getLogger(__name__)


class PromptSampler:
    """Generates prompts for code evolution in SysEvolve"""

    def __init__(self, template_dir: Optional[str] = None, config: Optional[Any] = None):
        self.template_manager = TemplateManager(template_dir)
        self.config = config
        logger.info("Initialized prompt sampler")

    def build_evaluation_prompt(self, program_code: str) -> Dict[str, str]:
        """
        Build a prompt for LLM-based evaluation
        
        Args:
            program_code: The code to evaluate
            
        Returns:
            Dictionary with 'system' and 'user' keys
        """
        # Get the evaluation template
        evaluation_template = self.template_manager.get_template("evaluation")
        evaluator_system_template = self.template_manager.get_template("evaluator_system_message")
        
        # Format the user message with the program code
        user_message = evaluation_template.format(current_program=program_code)
        
        return {
            "system": evaluator_system_template,
            "user": user_message,
        }

    def build_evolution_prompt(
        self,
        current_program: str,
        program_metrics: Dict[str, float] = {},
        language: str = "python",
        evolution_context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """
        Build a prompt for code evolution
        
        Args:
            current_program: Current program code
            program_metrics: Dictionary of metric names to values
            language: Programming language
            evolution_context: Evolution context from evolution method
            **kwargs: Additional keys to replace in the prompt
            
        Returns:
            Dictionary with 'system' and 'user' keys
        """
        # Get the system message from config or fall back to template
        # Check if system message should be included based on run_with_system_message setting
        if (self.config and hasattr(self.config, 'prompt') and 
            hasattr(self.config.prompt, 'run_with_system_message') and 
            not self.config.prompt.run_with_system_message):
            # System message is disabled, use empty string
            system_message = ""
        elif self.config and hasattr(self.config, 'prompt') and hasattr(self.config.prompt, 'system_message'):
            system_message = self.config.prompt.system_message
            # If system_message is a template name rather than content, get the template
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)
        else:
            system_message = self.template_manager.get_template("system_message")
        
        # Get the user template based on evolution mode
        if self.config and hasattr(self.config, 'diff_based_evolution') and self.config.diff_based_evolution:
            user_template = self.template_manager.get_template("diff_user")
        else:
            user_template = self.template_manager.get_template("full_rewrite_user")
        
        # Format metrics
        metrics_str = self._format_metrics(program_metrics)
        
        # Simple improvement areas
        improvement_areas = "Focus on optimizing the code for better performance on the target metrics"
        
        # Get evolution history from context if provided
        evolution_history = ""
        if evolution_context:
            evolution_history = evolution_context.get("evolution_history", "")
        
        # Format the final user message
        user_message = user_template.format(
            metrics=metrics_str,
            improvement_areas=improvement_areas,
            evolution_history=evolution_history,
            current_program=current_program,
            language=language,
            artifacts="",  # Simplified for SysEvolve
            **kwargs,
        )
        
        return {
            "system": system_message,
            "user": user_message,
        }

    def _format_metrics(self, metrics: Dict[str, float]) -> str:
        """Format metrics for the prompt"""
        if not metrics:
            return "No metrics available"
            
        formatted_parts = []
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                formatted_parts.append(f"- {name}: {value:.4f}")
            else:
                formatted_parts.append(f"- {name}: {value}")
        return "\n".join(formatted_parts)
