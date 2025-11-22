"""
Simple configuration for SysEvolve
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class LLMModelConfig:
    """Configuration for a single LLM model"""

    # API configuration
    api_base: str = None
    api_key: Optional[str] = None
    name: str = None

    # Weight for model in ensemble
    weight: float = 1.0

    # Generation parameters
    system_message: Optional[str] = None
    temperature: float = None
    top_p: float = None
    max_tokens: int = None

    # Request parameters
    timeout: int = None
    retries: int = None
    retry_delay: int = None

    # Reproducibility
    random_seed: Optional[int] = None


@dataclass
class LLMConfig(LLMModelConfig):
    """Configuration for LLM models"""

    # API configuration
    api_base: str = "https://api.openai.com/v1"

    # Generation parameters
    system_message: Optional[str] = "system_message"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 4096

    # Request parameters
    timeout: int = 60
    retries: int = 3
    retry_delay: int = 5

    # n-model configuration for evolution LLM ensemble
    models: List[LLMModelConfig] = field(
        default_factory=lambda: [
            LLMModelConfig(name="gpt-4o-mini", weight=0.8),
            LLMModelConfig(name="gpt-4o", weight=0.2),
        ]
    )

    # n-model configuration for evaluator LLM ensemble
    evaluator_models: List[LLMModelConfig] = field(default_factory=lambda: [])

    # Backwardes compatibility with primary_model(_weight) options
    primary_model: str = None
    primary_model_weight: float = None
    secondary_model: str = None
    secondary_model_weight: float = None

    def __post_init__(self):
        """Post-initialization to set up model configurations"""
        # Handle backward compatibility for primary_model(_weight) and secondary_model(_weight).
        if (self.primary_model or self.primary_model_weight) and len(self.models) < 1:
            # Ensure we have a primary model
            self.models.append(LLMModelConfig())
        if self.primary_model:
            self.models[0].name = self.primary_model
        if self.primary_model_weight:
            self.models[0].weight = self.primary_model_weight

        if (self.secondary_model or self.secondary_model_weight) and len(self.models) < 2:
            # Ensure we have a second model
            self.models.append(LLMModelConfig())
        if self.secondary_model:
            self.models[1].name = self.secondary_model
        if self.secondary_model_weight:
            self.models[1].weight = self.secondary_model_weight

        # If no evaluator models are defined, use the same models as for evolution
        if not self.evaluator_models or len(self.evaluator_models) < 1:
            self.evaluator_models = self.models.copy()

        # Update models with shared configuration values as fallbacks
        # Note: Don't include api_base or api_key in shared_config to preserve individual model's values
        # Individual models can have their own api_base, api_key, temperature, top_p, max_tokens, timeout, retries, retry_delay, random_seed
        # Provide fallback values for parameters that are None in individual models (but don't override explicit values)
        shared_config = {
            "api_base": self.api_base,
            "api_key": self.api_key,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retries": self.retries,
            "retry_delay": self.retry_delay,
            "random_seed": self.random_seed,
        }
        # Use overwrite=False to only update parameters that are None in individual models
        # This preserves individual model's explicit values while providing fallbacks for None values
        self.update_model_params(shared_config, overwrite=False)

    def update_model_params(self, args: Dict[str, Any], overwrite: bool = False) -> None:
        """Update model parameters for all models"""
        for model in self.models + self.evaluator_models:
            for key, value in args.items():
                if overwrite or getattr(model, key, None) is None:
                    setattr(model, key, value)


@dataclass
class PromptConfig:
    """Prompt-related configuration."""

    system_message: str = "system_message"
    run_with_system_message: bool = True  # Whether to include system message in each iteration
    
    # Number of examples to include in the prompt
    num_top_programs: int = 2
    num_random_programs: int = 5


def _process_env_var(value: Optional[Union[str, Any]]) -> Optional[Any]:
    """Replace ${ENV_VAR} tokens with environment values if present."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("${") and stripped.endswith("}"):
            env_name = stripped[2:-1]
            env_value = os.environ.get(env_name)
            # Provide default values for common environment variables
            if env_value is None:
                if env_name == "OPENAI_API_BASE":
                    env_value = "https://api.openai.com/v1"
                elif env_name == "OPENAI_API_KEY":
                    env_value = None  # Let it fail if no API key
            return env_value
    return value


def _llm_model_from_dict(model_dict: Dict[str, Any]) -> LLMModelConfig:
    """Create LLMModelConfig from dict, expanding env vars."""
    processed: Dict[str, Any] = {}
    for k, v in model_dict.items():
        processed[k] = _process_env_var(v)
    return LLMModelConfig(**processed)


@dataclass
class Config:
    """Master configuration for SysEvolve (replaces SimpleConfig)."""

    # General settings
    max_iterations: int = 100
    log_level: str = "INFO"
    log_dir: Optional[str] = None
    output_dir: Optional[str] = None
    language: Optional[str] = None

    # Checkpoint settings
    checkpoint_interval: int = 50
    enable_checkpoints: bool = True
    log_prompts: bool = True  # Log prompts and responses to checkpoints

    # Component configurations
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)

    # Evolution settings
    population_size: int = 50
    max_code_length: int = 10000
    elite_ratio: float = 0.2
    evolution_method: str = "base"  # Options: "base", "none"
    diff_based_evolution: bool = False  # Enable diff-based evolution instead of full rewrite

    # Evaluation settings
    timeout: int = 300
    max_retries: int = 3

    # Parallel execution settings
    parallel_evaluations: int = 1  # Number of parallel evaluations (1 = sequential)
    enable_parallel: bool = False  # Enable parallel execution based on evolution method

    # Cascade evaluation settings
    cascade_evaluation: bool = True

    # LLM feedback settings
    use_llm_feedback: bool = False
    llm_feedback_weight: float = 0.1

    # Backward-compat convenience fields
    api_base: str = "https://api.openai.com/v1"
    api_key: Optional[str] = None
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 2048

    def __post_init__(self):
        # Populate API defaults from environment if missing
        if not self.api_key:
            self.api_key = os.environ.get("OPENAI_API_KEY")
        env_api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
        if env_api_base:
            self.api_base = env_api_base

        # Sync top-level convenience fields into llm config
        # Note: Don't include individual model parameters in sync_params to preserve individual model's values
        # Individual models can have their own api_base, api_key, temperature, top_p, max_tokens, timeout, retries, retry_delay, random_seed, system_message
        # Only sync parameters that are truly global and should override individual model settings
        # (Currently no such parameters exist, so we don't sync anything)
        
        # Mirror system_message only if individual models don't have their own
        # This preserves individual model's system_message if set, but provides a fallback
        for model in self.llm.models + self.llm.evaluator_models:
            if not model.system_message:
                model.system_message = self.prompt.system_message

    @classmethod
    def from_yaml(cls, path: Union[str, os.PathLike]) -> "Config":
        """Load configuration from a YAML file"""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create configuration from a dictionary"""
        # Handle nested configurations
        config = Config()

        # Update top-level fields
        for key, value in config_dict.items():
            if key not in ["llm", "prompt"] and hasattr(config, key):
                # Normalize log level casing
                if key == "log_level" and isinstance(value, str):
                    value = value.upper()
                setattr(config, key, value)

        # Update nested configs
        if "llm" in config_dict:
            llm_dict = config_dict["llm"]
            
            # Helper function to process environment variables in model configs
            def process_env_vars_in_model(model_dict):
                """Process environment variables in model configuration."""
                if "api_key" in model_dict:
                    api_key = str(model_dict["api_key"]).strip()
                    if api_key.startswith("${") and api_key.endswith("}"):
                        env_var_name = api_key[2:-1]
                        api_key_env = os.environ.get(env_var_name)
                        if api_key_env is not None:
                            model_dict["api_key"] = api_key_env
                return model_dict
            
            if "models" in llm_dict:
                # Process environment variables for each model before creating LLMModelConfig
                processed_models = []
                for m in llm_dict["models"]:
                    processed_model = process_env_vars_in_model(dict(m))
                    processed_models.append(LLMModelConfig(**processed_model))
                llm_dict["models"] = processed_models
                
            if "evaluator_models" in llm_dict:
                # Process environment variables for each evaluator model
                processed_eval_models = []
                for m in llm_dict["evaluator_models"]:
                    processed_model = process_env_vars_in_model(dict(m))
                    processed_eval_models.append(LLMModelConfig(**processed_model))
                llm_dict["evaluator_models"] = processed_eval_models
                
            # Also handle top-level api_key for backward compatibility
            api_key = llm_dict.get("api_key", "").strip()
            if api_key.startswith("${") and api_key.endswith("}"):
                api_key_env = os.environ.get(api_key[2:-1])
                if api_key_env is not None:
                    llm_dict["api_key"] = api_key_env
            config.llm = LLMConfig(**llm_dict)
        if "prompt" in config_dict:
            config.prompt = PromptConfig(**config_dict["prompt"])
        
        # Handle top-level system_message and run_with_system_message (support for backward compatibility)
        if "system_message" in config_dict and config_dict["system_message"] is not None:
            config.prompt.system_message = config_dict["system_message"]
        if "run_with_system_message" in config_dict:
            config.prompt.run_with_system_message = config_dict["run_with_system_message"]

        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary"""
        return {
            # General settings
            "max_iterations": self.max_iterations,
            "checkpoint_interval": self.checkpoint_interval,
            "log_level": self.log_level,
            "log_dir": self.log_dir,
            "output_dir": self.output_dir,
            "language": self.language,
            "enable_checkpoints": self.enable_checkpoints,
            "log_prompts": self.log_prompts,
            # Component configurations
            "llm": {
                "models": self.llm.models,
                "evaluator_models": self.llm.evaluator_models,
                "api_base": self.llm.api_base,
                "temperature": self.llm.temperature,
                "top_p": self.llm.top_p,
                "max_tokens": self.llm.max_tokens,
                "timeout": self.llm.timeout,
                "retries": self.llm.retries,
                "retry_delay": self.llm.retry_delay,
            },
            "prompt": {
                "system_message": self.prompt.system_message,
                "run_with_system_message": self.prompt.run_with_system_message,
                "num_top_programs": self.prompt.num_top_programs,
                "num_random_programs": self.prompt.num_random_programs,
            },
            # Evolution settings
            "population_size": self.population_size,
            "max_code_length": self.max_code_length,
            "elite_ratio": self.elite_ratio,
            "evolution_method": self.evolution_method,
            "diff_based_evolution": self.diff_based_evolution,
            # Evaluation settings
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "parallel_evaluations": self.parallel_evaluations,
            "enable_parallel": self.enable_parallel,
            "cascade_evaluation": self.cascade_evaluation,
            "use_llm_feedback": self.use_llm_feedback,
            "llm_feedback_weight": self.llm_feedback_weight,
        }

    def to_yaml(self, path: Union[str, os.PathLike]) -> None:
        """Save configuration to a YAML file"""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def config_from_dict(cfg: Dict[str, Any]) -> Config:
    """Create Config from a plain dict (YAML-loaded)."""
    config_kwargs: Dict[str, Any] = {}

    # Top-level fields present in Config
    for key in [
        "max_iterations",
        "log_level",
        "log_dir",
        "output_dir",
        "language",
        "checkpoint_interval",
        "enable_checkpoints",
        "log_prompts",
        "api_base",
        "api_key",
        "model",
        "temperature",
        "top_p",
        "max_tokens",
        "population_size",
        "elite_ratio",
        "evolution_method",
        "diff_based_evolution",
        "timeout",
        "max_retries",
        "parallel_evaluations",
        "enable_parallel",
        "cascade_evaluation",
        "use_llm_feedback",
        "llm_feedback_weight",
    ]:
        if key in cfg:
            value = cfg[key]
            if key in ("api_key",):
                value = _process_env_var(value)
            config_kwargs[key] = value

    # Build LLMConfig (models and evaluator_models)
    llm_kwargs: Dict[str, Any] = {}
    models_cfg = cfg.get("models")
    if isinstance(models_cfg, list):
        llm_kwargs["models"] = [_llm_model_from_dict(m) for m in models_cfg]
    evaluator_models_cfg = cfg.get("evaluator_models")
    if isinstance(evaluator_models_cfg, list):
        llm_kwargs["evaluator_models"] = [_llm_model_from_dict(m) for m in evaluator_models_cfg]
    # Allow api_base/api_key at top-level for convenience
    if "api_base" in cfg:
        llm_kwargs["api_base"] = cfg["api_base"]
    if "api_key" in cfg:
        llm_kwargs["api_key"] = _process_env_var(cfg["api_key"])  # support ${ENV}
    if "temperature" in cfg:
        llm_kwargs["temperature"] = cfg["temperature"]
    if "top_p" in cfg:
        llm_kwargs["top_p"] = cfg["top_p"]
    if "max_tokens" in cfg:
        llm_kwargs["max_tokens"] = cfg["max_tokens"]
    if "timeout" in cfg:
        llm_kwargs["timeout"] = cfg["timeout"]
    llm_config = LLMConfig(**llm_kwargs) if llm_kwargs else LLMConfig()
    config_kwargs["llm"] = llm_config

    # Prompt configuration (support top-level system_message)
    prompt_cfg = PromptConfig()
    if "system_message" in cfg and cfg["system_message"] is not None:
        prompt_cfg.system_message = cfg["system_message"]
    config_kwargs["prompt"] = prompt_cfg

    return Config(**config_kwargs)


def load_config(config_path: Optional[Union[str, os.PathLike]] = None) -> Config:
    """Load configuration from a YAML file or use defaults"""
    if config_path and os.path.exists(config_path):
        config = Config.from_yaml(config_path)
    else:
        config = Config()

        # Use environment variables if available
        api_key = os.environ.get("OPENAI_API_KEY")
        api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")

        config.llm.update_model_params({"api_key": api_key, "api_base": api_base})

    # Make the system message available to the individual models, in case it is not provided from the prompt sampler
    config.llm.update_model_params({"system_message": config.prompt.system_message})

    return config

# Backward compatibility
SimpleConfig = Config
