"""Capture decorated instruction functions with symbolic operands."""

import inspect
from contextvars import ContextVar

from ..expressions import Index
from ..nodes import Name
from ..syntax import validate_identifier
from .definition import InstructionDefinition, Width


_active = ContextVar("active_instruction")


def _get_active_instruction():
    try:
        return _active.get()
    except LookupError:
        raise RuntimeError("expected an active @isa.instruction definition") from None


def compile_instruction(isa, name, function) -> InstructionDefinition:
    operands = {}
    parameters = inspect.signature(function, eval_str=True).parameters
    for parameter in parameters.values():
        if (
            parameter.kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            or parameter.default is not inspect.Parameter.empty
            or not isinstance(parameter.annotation, Width)
        ):
            raise TypeError(
                f"{name}.{parameter.name}: expected a required u16/u32/u64 operand"
            )
        operand = validate_identifier(parameter.name)
        operands[operand] = parameter.annotation

    arguments = [Index(Name(operand)) for operand in operands]
    definition = InstructionDefinition(isa, name, operands)
    token = _active.set(definition)
    try:
        if function(*arguments) is not None:
            raise ValueError(f"{name}: define effects with .next assignments")
    finally:
        _active.reset(token)
    if (
        not definition.predicates
        or definition.reads is None
        or definition.writes is None
    ):
        raise ValueError(f"{name}: declare requires, reads and writes")
    if bool(definition.writes) != bool(definition.equations):
        raise ValueError(f"{name}: writes and next-state equations must agree")
    return definition
