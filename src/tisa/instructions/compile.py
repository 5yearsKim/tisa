"""Capture decorated instruction functions with symbolic operands."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Iterator
from string import Formatter
from types import FunctionType
from typing import TYPE_CHECKING

from ..dtype import IntegerType, u16, u32, u64
from ..nodes import (
    BankAccess,
    Binary,
    Call,
    Cast,
    Choice,
    Comparison,
    Expression,
    Name,
    Slice,
)
from ..parser import ParsedFunction
from ..utils import validate_identifier
from .control import capture_body, capturing
from .definition import GuardedWrite, InstructionDefinition

if TYPE_CHECKING:
    from ..isa import ISA


def compile_instruction(
    isa: ISA,
    name: str,
    function: FunctionType | ParsedFunction,
    *,
    c: str | None = None,
) -> InstructionDefinition:
    operands = {}
    arguments = []
    keywords = {}
    signature_owner = (
        function.function if isinstance(function, ParsedFunction) else function
    )
    signature = inspect.signature(signature_owner, eval_str=True)
    for parameter in signature.parameters.values():
        if (
            parameter.kind
            not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            or parameter.default is not inspect.Parameter.empty
            or not isinstance(parameter.annotation, IntegerType)
            or parameter.annotation not in (u16, u32, u64)
        ):
            raise TypeError(
                f"{name}.{parameter.name}: expected a required u16/u32/u64 operand"
            )
        operand = validate_identifier(parameter.name)
        operands[operand] = parameter.annotation
        if parameter.kind == inspect.Parameter.KEYWORD_ONLY:
            keywords[operand] = Name(operand)
        else:
            arguments.append(Name(operand))

    if c is not None:
        validate_c_template(name, c, operands)
    definition = InstructionDefinition(isa, name, operands, signature=signature, c=c)
    with capturing(definition):
        if capture_body(function, arguments, keywords) is not None:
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


def validate_c_template(
    name: str, template: str, operands: dict[str, IntegerType]
) -> None:
    if not isinstance(template, str) or not template.strip():
        raise TypeError(f"{name}: c must be a nonempty template string")
    try:
        fields = list(Formatter().parse(template))
    except ValueError as error:
        raise ValueError(f"{name}: invalid C template: {error}") from error
    for _, operand, format_spec, conversion in fields:
        if operand is None:
            continue
        if operand not in operands:
            raise ValueError(f"{name}: unknown C template operand {operand!r}")
        if format_spec or conversion is not None:
            raise ValueError(f"{name}: use plain operand names in C templates")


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
        case Cast(operand=operand):
            yield from bank_reads(operand)
        case GuardedWrite(condition, value):
            yield from bank_reads(condition)
            yield from bank_reads(value)
        case Choice(condition, when_true, when_false):
            yield from bank_reads(condition)
            yield from bank_reads(when_true)
            yield from bank_reads(when_false)
