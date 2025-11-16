"""
Learning rate scheduler for controlling mutation magnitude in code evolution.
"""

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class LRSchedulerConfig:
    """Configuration for learning rate (max line changes) scheduling"""

    scheduler_type: str = "constant"
    initial_lr: int = 10
    min_lr: int = 1
    max_lr: int = 50
    warmup_iterations: int = 50
    cosine_cycles: float = 1.0
    step_size: int = 100
    gamma: float = 0.5
    final_lr: int = 3


class LearningRateScheduler:
    """Controls maximum allowed line changes per iteration"""

    def __init__(self, config: LRSchedulerConfig, total_iterations: int):
        self.config = config
        self.total_iterations = total_iterations
        self.current_iteration = 0

    def get_lr(self, iteration: Optional[int] = None) -> int:
        """Get max line changes for given iteration"""
        t = iteration if iteration is not None else self.current_iteration

        if self.config.scheduler_type == "constant":
            return self.config.initial_lr
        elif self.config.scheduler_type == "linear":
            return self._linear(t)
        elif self.config.scheduler_type == "cosine":
            return self._cosine(t)
        elif self.config.scheduler_type == "warmup_cosine":
            return self._warmup_cosine(t)
        elif self.config.scheduler_type == "step":
            return self._step(t)
        else:
            return self.config.initial_lr

    def step(self) -> int:
        """Increment iteration and return current lr"""
        lr = self.get_lr(self.current_iteration)
        self.current_iteration += 1
        return lr

    def _linear(self, t: int) -> int:
        """Linear decay from initial_lr to final_lr"""
        progress = min(t / max(self.total_iterations - 1, 1), 1.0)
        lr = self.config.initial_lr - (self.config.initial_lr - self.config.final_lr) * progress
        return max(int(lr), self.config.min_lr)

    def _cosine(self, t: int) -> int:
        """Cosine annealing"""
        progress = min(t / max(self.total_iterations - 1, 1), 1.0)
        cosine_val = 0.5 * (1 + math.cos(math.pi * progress * self.config.cosine_cycles))
        lr = self.config.min_lr + (self.config.max_lr - self.config.min_lr) * cosine_val
        return max(int(lr), self.config.min_lr)

    def _warmup_cosine(self, t: int) -> int:
        """Warmup followed by cosine decay"""
        if t < self.config.warmup_iterations:
            # Linear warmup
            progress = t / max(self.config.warmup_iterations, 1)
            lr = self.config.min_lr + (self.config.max_lr - self.config.min_lr) * progress
            return max(int(lr), self.config.min_lr)
        else:
            # Cosine decay
            t_after_warmup = t - self.config.warmup_iterations
            total_after_warmup = max(self.total_iterations - self.config.warmup_iterations, 1)
            progress = min(t_after_warmup / total_after_warmup, 1.0)
            cosine_val = 0.5 * (1 + math.cos(math.pi * progress * self.config.cosine_cycles))
            lr = self.config.min_lr + (self.config.max_lr - self.config.min_lr) * cosine_val
            return max(int(lr), self.config.min_lr)

    def _step(self, t: int) -> int:
        """Step decay"""
        lr = self.config.initial_lr * (self.config.gamma ** (t // self.config.step_size))
        return max(int(lr), self.config.min_lr)
