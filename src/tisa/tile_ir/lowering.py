"""Interpret rule bodies over concrete view metadata and emit instruction calls."""

from __future__ import annotations

import ast
import inspect
import operator
from collections.abc import Iterable, Mapping
from types import FunctionType
from typing import TYPE_CHECKING

from ..parser import ParsedFunction, TisaParser
from ..states.definition import Dimension
from .rules import Rule, match_view
from .types import Bank, Locations
from .views import View

if TYPE_CHECKING:
    from ..isa import ISA

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_VIEW_PROPERTIES = frozenset(("bank", "shape", "slot", "byte_address", "byte_strides"))
ExpandedInstruction = tuple[str, tuple[int, ...]]


class RuleBody:
    def __init__(self, isa: ISA) -> None:
        self.isa = isa
        self.calls: list[ExpandedInstruction] = []
        self.active: set[FunctionType] = set()

    def run(self, source: ParsedFunction, arguments: Mapping[str, object]) -> object:
        if source.function in self.active:
            raise source.error(
                source.node, "recursive tile rule helpers are unsupported"
            )
        self.active.add(source.function)
        try:
            _, result = self.block(source, source.node.body, dict(arguments))
        finally:
            self.active.remove(source.function)
        return result

    def block(
        self,
        source: ParsedFunction,
        body: Iterable[ast.stmt],
        values: dict[str, object],
    ) -> tuple[bool, object]:
        for statement in body:
            try:
                match statement:
                    case ast.Assign(targets=[target], value=value):
                        self.assign(
                            source, target, self.value(source, value, values), values
                        )
                    case ast.If(test=test, body=when_true, orelse=when_false):
                        condition = self.value(source, test, values)
                        if type(condition) is not bool:
                            raise ValueError("tile rule condition must be a comparison")
                        returned, result = self.block(
                            source, when_true if condition else when_false, values
                        )
                        if returned:
                            return True, result
                    case ast.Expr(value=ast.Call() as call):
                        self.value(source, call, values)
                    case ast.Expr(value=ast.Constant(value=str())):
                        continue
                    case ast.Return(value=value):
                        return True, None if value is None else self.value(
                            source, value, values
                        )
                    case _:
                        raise ValueError("unsupported statement in tile rule")
            except (TypeError, ValueError, ArithmeticError) as error:
                raise source.error(statement, str(error)) from error
        return False, None

    def assign(
        self,
        source: ParsedFunction,
        target: ast.expr,
        value: object,
        values: dict[str, object],
    ) -> None:
        if isinstance(target, ast.Name):
            values[target.id] = value
        elif (
            isinstance(target, ast.Tuple)
            and isinstance(value, tuple)
            and len(target.elts) == len(value)
        ):
            for item, element in zip(target.elts, value, strict=True):
                self.assign(source, item, element, values)
        else:
            raise source.error(target, "expected a local tile rule binding")

    def value(
        self, source: ParsedFunction, node: ast.expr, values: Mapping[str, object]
    ) -> object:
        def evaluate(child: ast.expr) -> object:
            return self.value(source, child, values)

        match node:
            case ast.Name(id=name) if name in values or name in source.names:
                return values[name] if name in values else source.names[name]
            case ast.Constant(value=value) if type(value) is int:
                return value
            case ast.Attribute(value=value, attr=attr):
                owner = evaluate(value)
                if isinstance(owner, View) and attr in _VIEW_PROPERTIES:
                    return getattr(owner, attr)
                if isinstance(owner, Locations) and attr in owner.banks:
                    return owner.banks[attr]
            case ast.Subscript(value=value, slice=index):
                items, offset = evaluate(value), evaluate(index)
                if (
                    isinstance(items, tuple)
                    and type(offset) is int
                    and -len(items) <= offset < len(items)
                ):
                    return items[offset]
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
                a, b = evaluate(left), evaluate(right)
                if type(a) is int and type(b) is int:
                    return _BINARY[type(op)](a, b)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                value = evaluate(operand)
                if type(value) is int:
                    return -value
            case ast.Compare(left=left, ops=[op], comparators=[right]) if (
                type(op) in _COMPARE
            ):
                a, b = evaluate(left), evaluate(right)
                if (
                    type(a) is int
                    and type(b) is int
                    or (
                        isinstance(a, Bank)
                        and isinstance(b, Bank)
                        and isinstance(op, (ast.Eq, ast.NotEq))
                    )
                ):
                    return _COMPARE[type(op)](a, b)
            case ast.Call() as call:
                return self.call(source, call, values)
        raise source.error(node, "unsupported expression in tile rule")

    def call(
        self, source: ParsedFunction, call: ast.Call, values: Mapping[str, object]
    ) -> object:
        args = [self.value(source, operand, values) for operand in call.args]
        kwargs = {}
        for keyword in call.keywords:
            if keyword.arg is None or keyword.arg in kwargs:
                raise ValueError("tile rule calls require explicit, unique operands")
            kwargs[keyword.arg] = self.value(source, keyword.value, values)
        if (
            isinstance(call.func, ast.Attribute)
            and self.value(source, call.func.value, values) is self.isa
        ):
            name = call.func.attr
            definition = self.isa._instructions.get(name)
            if definition is None:
                raise ValueError(f"unknown instruction {name!r} on {self.isa.name}")
            operands = tuple(
                definition.signature.bind(*args, **kwargs).arguments.values()
            )
            for (parameter, dtype), operand in zip(
                definition.operands.items(), operands, strict=True
            ):
                minimum, maximum = dtype.bounds
                if type(operand) is not int or not minimum <= operand <= maximum:
                    raise ValueError(
                        f"{name}: operand {parameter!r} is outside {dtype}"
                    )
            self.calls.append((name, operands))
            return None
        function = self.value(source, call.func, values)
        if (
            isinstance(function, FunctionType)
            and function.__module__ == source.function.__module__
        ):
            bound = inspect.signature(function).bind(*args, **kwargs)
            bound.apply_defaults()
            return self.run(TisaParser.parse(function), bound.arguments)
        raise ValueError("expected an instruction call or a local tile rule helper")


def lower_rule(
    isa: ISA,
    rule: Rule,
    operands: Mapping[str, View | int],
    dimensions: dict[Dimension, int],
) -> tuple[list[ExpandedInstruction], View | None]:
    body = RuleBody(isa)
    result = body.run(rule.source, operands)
    if rule.result is None:
        if result is not None:
            raise ValueError("tile rule has no declared result")
    elif not isinstance(result, View):
        raise ValueError("tile rule must return its declared tile view")
    else:
        match_view(result, rule.result, dimensions, "return value")
    return body.calls, result
