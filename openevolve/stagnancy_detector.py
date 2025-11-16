"""
Stagnancy detection helpers for evolutionary process monitoring.
"""
import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class StagnancyDetector:
    """
    Tracks stagnancy state and detects plateaus in best program.
    """

    def __init__(self, window_size: int = 10):
        """
        Initialize stagnancy detector.

        Args:
            window_size: Number of consecutive iterations with unchanged best program
                        to consider as stagnation.
        """
        self.window_size = window_size
        self._last_best_id: Optional[str] = None
        self._stable_best_count: int = 0
        self._last_best_score: Optional[float] = None

    def update(self, current_best_id: Optional[str], current_best_score: Optional[float] = None) -> Dict[str, Any]:
        """
        Update stagnancy state with current best program.

        Args:
            current_best_id: ID of current best program
            current_best_score: Score of current best program (optional, for logging)

        Returns:
            Dictionary with stagnancy status:
            {
                "stagnant": bool,
                "stable_iters": int,
                "window_size": int,
                "best_id": str,
                "best_score": float (if provided)
            }
        """
        if not current_best_id:
            return {
                "stagnant": False,
                "stable_iters": 0,
                "window_size": self.window_size,
                "best_id": None,
                "best_score": current_best_score,
            }

        # Check if best program changed
        if self._last_best_id == current_best_id:
            # Same best program - increment counter
            self._stable_best_count += 1
        else:
            # New best program - reset counter
            self._last_best_id = current_best_id
            self._stable_best_count = 1
            self._last_best_score = current_best_score

        # Determine if stagnant
        is_stagnant = self._stable_best_count >= self.window_size

        return {
            "stagnant": is_stagnant,
            "stable_iters": self._stable_best_count,
            "window_size": self.window_size,
            "best_id": current_best_id,
            "best_score": current_best_score if current_best_score is not None else self._last_best_score,
        }

    def reset(self) -> None:
        """Reset stagnancy state (e.g., after a breakthrough)."""
        self._last_best_id = None
        self._stable_best_count = 0
        self._last_best_score = None


def log_stagnancy_event(
    log_dir: Optional[str],
    event_type: str,
    stagnancy_status: Dict[str, Any],
    iteration: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Log stagnancy event to stagnancy_events.jsonl.

    Args:
        log_dir: Directory to write log file (if None, logging is skipped)
        event_type: Type of event ("plateau_detected", "best_changed", "update", etc.)
        stagnancy_status: Status dict from StagnancyDetector.update()
        iteration: Current iteration number (optional)
        metadata: Additional metadata to include (optional)
    """
    if not log_dir:
        return

    try:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "stagnancy_events.jsonl")

        event = {
            "ts": time.time(),
            "event": event_type,
            "iteration": iteration,
            "stagnant": stagnancy_status.get("stagnant", False),
            "stable_iters": stagnancy_status.get("stable_iters", 0),
            "window_size": stagnancy_status.get("window_size", 10),
            "best_id": stagnancy_status.get("best_id"),
            "best_score": stagnancy_status.get("best_score"),
        }

        if metadata:
            event.update(metadata)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    except Exception as e:
        logger.debug(f"Failed to log stagnancy event: {e}")

