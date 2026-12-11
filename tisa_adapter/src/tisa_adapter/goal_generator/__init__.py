"""Generate symbolic TISA goals from tensor graphs."""

from ..graph import GraphPattern
from .generator import GoalGenerator, generate_goals

__all__ = ["GoalGenerator", "GraphPattern", "generate_goals"]
