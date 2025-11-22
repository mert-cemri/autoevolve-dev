"""
Simple database for SysEvolve
"""

import json
import logging
import os
import random
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from sysevolve.utils.metrics_utils import safe_numeric_average

logger = logging.getLogger(__name__)


@dataclass
class Program:
    """Represents a program in the database"""
    
    # Program identification
    id: str
    code: str
    language: str = "python"
    
    # Evolution information
    parent_id: Optional[str] = None
    generation: int = 0
    timestamp: float = None
    iteration_found: int = 0  # Track which iteration this program was found
    
    # Performance metrics
    metrics: Dict[str, Any] = None
    
    # Derived features
    complexity: float = 0.0
    diversity: float = 0.0
    
    # Metadata
    metadata: Dict[str, Any] = None
    
    # Artifact storage
    artifacts_json: Optional[str] = None  # JSON-serialized small artifacts
    artifact_dir: Optional[str] = None  # Path to large artifact files
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
        if self.metrics is None:
            self.metrics = {}
        if self.metadata is None:
            self.metadata = {}
    
    @property
    def score(self) -> float:
        """Get the primary score for this program"""
        if "combined_score" in self.metrics:
            return self.metrics["combined_score"]
        elif "score" in self.metrics:
            return self.metrics["score"]
        else:
            # Return average of numeric metrics using safe utility
            return safe_numeric_average(self.metrics)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Program":
        """Create from dictionary representation"""
        # Get the valid field names for the Program dataclass
        from dataclasses import fields
        valid_fields = {f.name for f in fields(cls)}
        
        # Filter the data to only include valid fields
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        
        # Log if we're filtering out any fields
        if len(filtered_data) != len(data):
            filtered_out = set(data.keys()) - set(filtered_data.keys())
            logger.debug(f"Filtered out unsupported fields when loading Program: {filtered_out}")
        
        return cls(**filtered_data)


class SimpleDatabase:
    """Simple program database"""
    
    def __init__(self, config):
        self.config = config
        self.programs: Dict[str, Program] = {}
        self.best_program_id: Optional[str] = None
        self.last_iteration: int = 0
        self.prompts_by_program: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None
        
    def add(self, program: Program) -> None:
        """Add a program to the database"""
        self.programs[program.id] = program
        
        # Update best program if this is better
        if (self.best_program_id is None or 
            program.score > self.get_best_program().score):
            self.best_program_id = program.id
            logger.info(f"🌟 New best program: {program.id} with score {program.score:.4f}")
    
    def get(self, program_id: str) -> Optional[Program]:
        """Get a program by ID"""
        return self.programs.get(program_id)
    
    def get_best_program(self) -> Optional[Program]:
        """Get the best program"""
        if self.best_program_id:
            return self.programs.get(self.best_program_id)
        return None
    
    def log_prompt(
        self,
        program_id: str,
        template_key: str,
        prompt: Dict[str, str],
        responses: Optional[List[str]] = None,
    ) -> None:
        """
        Log a prompt for a program.
        Only logs if self.config.log_prompts is True.

        Args:
            program_id: ID of the program to log the prompt for
            template_key: Key for the prompt template
            prompt: Prompts in the format {template_key: { 'system': str, 'user': str }}.
            responses: Optional list of responses to the prompt, if available.
        """
        if not self.config.log_prompts:
            return

        if responses is None:
            responses = []
        prompt["responses"] = responses

        if self.prompts_by_program is None:
            self.prompts_by_program = {}

        if program_id not in self.prompts_by_program:
            self.prompts_by_program[program_id] = {}
        self.prompts_by_program[program_id][template_key] = prompt
    
    def get_elite_programs(self) -> List[Program]:
        """Get the top performing programs"""
        if not self.programs:
            return []
        
        # Sort by score and return top programs
        sorted_programs = sorted(self.programs.values(), key=lambda p: p.score, reverse=True)
        elite_count = max(1, int(len(sorted_programs) * self.config.elite_ratio))
        return sorted_programs[:elite_count]
    
    def get_top_programs(self, n: int = 10) -> List[Program]:
        """Get the top N programs based on score"""
        if not self.programs:
            return []
        
        # Sort by score and return top N programs
        sorted_programs = sorted(self.programs.values(), key=lambda p: p.score, reverse=True)
        return sorted_programs[:n]
    
    def sample_random_programs(self, n: int = 5) -> List[Program]:
        """Sample N random programs from the population"""
        if not self.programs:
            return []
        
        programs = list(self.programs.values())
        if len(programs) <= n:
            return programs
        
        return random.sample(programs, n)
    
    def sample_program(self) -> Optional[Program]:
        """Sample a program for evolution (prefer better programs)"""
        if not self.programs:
            return None
        
        # Weighted sampling favoring better programs
        programs = list(self.programs.values())
        weights = [p.score + 0.1 for p in programs]  # Add small constant to avoid zero weights
        
        return random.choices(programs, weights=weights)[0]
    
    def get_population_size(self) -> int:
        """Get current population size"""
        return len(self.programs)
    
    def should_evolve(self) -> bool:
        """Check if we should continue evolving"""
        return len(self.programs) < self.config.population_size
    
    def _save_program(
        self,
        program: Program,
        base_path: Optional[str] = None,
        prompts: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        """
        Save a program to disk
        
        Args:
            program: Program to save
            base_path: Base path to save to
            prompts: Optional prompts to save with the program, in the format {template_key: { 'system': str, 'user': str }}
        """
        if not base_path:
            return
        
        # Create programs directory if it doesn't exist
        programs_dir = os.path.join(base_path, "programs")
        os.makedirs(programs_dir, exist_ok=True)
        
        # Save program
        program_dict = program.to_dict()
        if prompts:
            program_dict["prompts"] = prompts
        program_path = os.path.join(programs_dir, f"{program.id}.json")
        
        with open(program_path, "w") as f:
            json.dump(program_dict, f)
    
    def save(self, path: str, iteration: int = 0) -> None:
        """
        Save the database to disk
        
        Args:
            path: Path to save to
            iteration: Current iteration number
        """
        if not path:
            logger.warning("No database path specified, skipping save")
            return
        
        # Create directory if it doesn't exist
        os.makedirs(path, exist_ok=True)
        
        # Save each program
        for program in self.programs.values():
            prompts = None
            if (
                self.config.log_prompts
                and self.prompts_by_program
                and program.id in self.prompts_by_program
            ):
                prompts = self.prompts_by_program[program.id]
            self._save_program(program, path, prompts=prompts)
        
        # Save metadata
        metadata = {
            "best_program_id": self.best_program_id,
            "last_iteration": iteration or self.last_iteration,
            "program_count": len(self.programs),
        }
        
        metadata_path = os.path.join(path, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved database with {len(self.programs)} programs to {path}")
    
    def load(self, path: str) -> None:
        """
        Load the database from disk
        
        Args:
            path: Path to load from
        """
        if not os.path.exists(path):
            logger.warning(f"Database path {path} does not exist, skipping load")
            return
        
        # Load metadata first
        metadata_path = os.path.join(path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            
            self.best_program_id = metadata.get("best_program_id")
            self.last_iteration = metadata.get("last_iteration", 0)
            
            logger.info(f"Loaded database metadata with last_iteration={self.last_iteration}")
        
        # Load programs
        programs_dir = os.path.join(path, "programs")
        if os.path.exists(programs_dir):
            for program_file in os.listdir(programs_dir):
                if program_file.endswith(".json"):
                    program_path = os.path.join(programs_dir, program_file)
                    try:
                        with open(program_path, "r") as f:
                            program_data = json.load(f)
                        
                        # Extract prompts if present
                        prompts = program_data.pop("prompts", None)
                        if prompts and self.config.log_prompts:
                            if self.prompts_by_program is None:
                                self.prompts_by_program = {}
                            program_id = program_data.get("id")
                            if program_id:
                                self.prompts_by_program[program_id] = prompts
                        
                        program = Program.from_dict(program_data)
                        self.programs[program.id] = program
                    except Exception as e:
                        logger.warning(f"Error loading program {program_file}: {str(e)}")
        
        logger.info(f"Loaded {len(self.programs)} programs from {path}")
