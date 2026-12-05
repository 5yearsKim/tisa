"""Declare portable goals with an explicit, qualified name."""

from collections.abc import Callable
from types import FunctionType

from ..utils import validate_identifier
from .compile import compile_goal
from .definition import GoalDefinition


def portable_goal(name: str) -> Callable[[FunctionType], GoalDefinition]:
    """Capture a target-independent contract under a qualified name."""
    if not isinstance(name, str) or "." not in name:
        raise ValueError("expected a qualified goal name such as 'vendor.matmul'")
    for part in name.split("."):
        validate_identifier(part)

    def register(function: FunctionType) -> GoalDefinition:
        definition = compile_goal(None, name, function)
        if definition.objective is not None:
            raise ValueError(
                "set the objective when selecting a schedule for a portable goal"
            )
        return definition

    return register
