"""Declare portable goals with an explicit, versioned name."""

from ..syntax import validate_identifier
from .capture import compile_goal


def goal(name, *, version):
    """Capture a target-independent contract under a qualified name."""
    if not isinstance(name, str) or "." not in name:
        raise ValueError("expected a qualified goal name such as 'vendor.matmul'")
    for part in name.split("."):
        validate_identifier(part)
    if type(version) is not int or version < 1:
        raise ValueError("goal version must be a positive integer")

    def register(function):
        definition = compile_goal(None, name, function, version=version)
        if definition.objective is not None:
            raise ValueError("set the objective when selecting a schedule for a portable goal")
        return definition

    return register
