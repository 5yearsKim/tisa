"""Capture decorated instruction functions with symbolic operands."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Iterator
from types import FunctionType
from typing import TYPE_CHECKING

from ..nodes import (
    BankAccess,
    Binary,
    Call,
    Choice,
    Comparison,
    Expression,
    Name,
    Slice,
)
from ..parser import ParsedFunction
from ..utils import validate_identifier
from .control import capture_body, capturing
from .definition import GuardedWrite, InstructionDefinition, Width

if TYPE_CHECKING:
    from ..isa import ISA


def compile_instruction(
    isa: ISA, name: str, function: FunctionType | ParsedFunction
) -> InstructionDefinition:
    operands = {}
    signature_owner = (
        function.function if isinstance(function, ParsedFunction) else function
    )
    parameters = inspect.signature(signature_owner, eval_str=True).parameters
    for parameter in parameters.values():
        if (
            parameter.kind
            not in (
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

    arguments = [Name(operand) for operand in operands]
    definition = InstructionDefinition(isa, name, operands)
    with capturing(definition):
        if capture_body(function, arguments) is not None:
            raise ValueError(f"{name}: define effects with .next assignments")
    if not any(block.predicates for block in definition.blocks()):
        raise ValueError(f"{name}: declare operand requirements with requires")
    definition.reads = list(
        dict.fromkeys(
            read
            for block in definition.blocks()
            for read in instruction_reads(block, block.equations)
        )
    )
    return definition


def instruction_reads(
    definition: InstructionDefinition,
    equations: Iterable[tuple[BankAccess, Expression | GuardedWrite]],
) -> list[BankAccess]:
    expressions = list(definition.predicates)
    expressions.extend(branch.condition for branch in definition.branches)
    expressions.extend(
        value.condition
        for _, value in definition.equations
        if isinstance(value, GuardedWrite)
    )
    expressions.extend(bound.selector for bound in definition.write_bounds)
    for target, value in equations:
        expressions.extend((target.selector, value))
    return list(
        dict.fromkeys(
            access for expression in expressions for access in bank_reads(expression)
        )
    )


def bank_reads(
    expression: Expression | GuardedWrite,
) -> Iterator[BankAccess]:
    """Yield all possible input locations, including reads used for addressing."""
    match expression:
        case BankAccess(selector=selector):
            yield expression
            yield from bank_reads(selector)
        case Binary(left, _, right) | Comparison(left, _, right) | Slice(left, right):
            yield from bank_reads(left)
            yield from bank_reads(right)
        case Call(_, arguments):
            for argument in arguments:
                yield from bank_reads(argument)
        case GuardedWrite(condition, value):
            yield from bank_reads(condition)
            yield from bank_reads(value)
        case Choice(condition, when_true, when_false):
            yield from bank_reads(condition)
            yield from bank_reads(when_true)
            yield from bank_reads(when_false)
