"""Declare portable contracts with an explicit, qualified name."""

from collections.abc import Callable
from types import FunctionType

from ..utils import validate_identifier
from .compile import compile_contract
from .definition import ContractDefinition


def portable_contract(name: str) -> Callable[[FunctionType], ContractDefinition]:
    """Capture a target-independent contract under a qualified name."""
    if not isinstance(name, str) or "." not in name:
        raise ValueError("expected a qualified contract name such as 'vendor.matmul'")
    for part in name.split("."):
        validate_identifier(part)

    def register(function: FunctionType) -> ContractDefinition:
        definition = compile_contract(None, name, function)
        if definition.objective is not None:
            raise ValueError(
                "set the objective when selecting a schedule for a portable contract"
            )
        return definition

    return register
