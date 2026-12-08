"""Register typed instruction expansions for tile operation patterns."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..dtype import IntegerType
from ..parser import ParsedFunction, TisaParser
from ..states.definition import Dimension
from .types import LocatedType
from .views import View

if TYPE_CHECKING:
    from types import FunctionType

    from ..isa import ISA

Form = Literal["call", "set", "add"]


@dataclass(frozen=True)
class Operation:
    isa: ISA
    name: str


class Operations:
    def __init__(self, isa: ISA) -> None:
        self._isa = isa
        self._rules: dict[str, list[Rule]] = {}

    def __getattr__(self, name: str) -> Operation:
        if name not in self._rules:
            raise AttributeError(f"unknown tile operation {name!r}")
        return Operation(self._isa, name)

    def _register(self, pattern: str, function: FunctionType) -> None:
        rule = Rule.parse(self._isa, pattern, function)
        self._rules.setdefault(rule.operation, []).append(rule)


@dataclass(frozen=True)
class Rule:
    source: ParsedFunction
    operation: str
    form: Form
    call_signature: inspect.Signature
    captures: tuple[str, ...]
    destination: str | None
    parameters: tuple[inspect.Parameter, ...]
    result: LocatedType | None

    @classmethod
    def parse(cls, isa: ISA, pattern: str, function: FunctionType) -> Rule:
        source = TisaParser.parse(function)
        try:
            (statement,) = ast.parse(pattern).body
        except (SyntaxError, ValueError):
            raise source.error(
                source.node, "expected one tile operation pattern"
            ) from None
        match statement:
            case ast.Expr(value=call):
                form, destination = "call", None
            case ast.Assign(targets=[ast.Name(id=destination)], value=call):
                form = "set"
            case ast.AugAssign(
                target=ast.Name(id=destination), op=ast.Add(), value=call
            ):
                form = "add"
            case _:
                raise source.error(
                    source.node, "expected a call, assignment, or += pattern"
                )
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise source.error(
                source.node, "expected a named tile operation in pattern"
            )
        if call.func.id.startswith("_"):
            raise source.error(source.node, "tile operation names must be public")

        call_parameters = []
        captures = []
        for argument, keyword in [
            *((argument, None) for argument in call.args),
            *((argument.value, argument.arg or "") for argument in call.keywords),
        ]:
            if not isinstance(argument, ast.Name) or keyword == "":
                raise source.error(
                    source.node, "tile pattern operands must be named captures"
                )
            kind = (
                inspect.Parameter.POSITIONAL_OR_KEYWORD
                if keyword is None
                else inspect.Parameter.KEYWORD_ONLY
            )
            call_parameters.append(inspect.Parameter(keyword or argument.id, kind))
            captures.append(argument.id)
        signature = inspect.signature(function, eval_str=True)
        names = (*captures, *((destination,) if destination is not None else ()))
        if len(set(names)) != len(names) or set(names) != signature.parameters.keys():
            raise source.error(
                source.node, "tile pattern captures must match the rule parameters"
            )
        for parameter in signature.parameters.values():
            annotation = parameter.annotation
            if (
                parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
                or parameter.default is not parameter.empty
                or not isinstance(annotation, (LocatedType, IntegerType))
                or (
                    isinstance(annotation, LocatedType)
                    and any(bank.isa is not isa for bank in annotation.banks)
                )
                or (
                    parameter.name == destination
                    and not isinstance(annotation, LocatedType)
                )
            ):
                raise source.error(
                    source.node, f"invalid tile parameter {parameter.name!r}"
                )
        result = signature.return_annotation
        if result not in (None, type(None), signature.empty):
            if (
                form != "call"
                or not isinstance(result, LocatedType)
                or any(bank.isa is not isa for bank in result.banks)
            ):
                raise source.error(
                    source.node, "expected a location-qualified tile return type"
                )
        else:
            result = None
        try:
            call_signature = inspect.Signature(call_parameters)
        except ValueError as error:
            raise source.error(source.node, str(error)) from error
        return cls(
            source,
            call.func.id,
            form,
            call_signature,
            tuple(captures),
            destination,
            tuple(signature.parameters.values()),
            result,
        )

    def capture(
        self,
        args: list[ast.expr],
        kwargs: Mapping[str, ast.expr],
        target: ast.expr | None,
    ) -> dict[str, ast.expr]:
        bindings = self.call_signature.bind(*args, **kwargs).arguments
        captures = dict(zip(self.captures, bindings.values(), strict=True))
        if self.destination is not None:
            if target is None:
                raise TypeError("tile rule requires a destination")
            captures[self.destination] = target
        return captures

    def bind(
        self, arguments: Mapping[str, View | int]
    ) -> tuple[dict[str, View | int], dict[Dimension, int]]:
        bound = {}
        dimensions: dict[Dimension, int] = {}
        slots = []
        for parameter in self.parameters:
            name = parameter.name
            value = arguments[name]
            annotation = parameter.annotation
            if isinstance(annotation, IntegerType):
                minimum, maximum = annotation.bounds
                if type(value) is not int or not minimum <= value <= maximum:
                    raise ValueError(f"{name} requires a {annotation} scalar")
            elif not isinstance(value, View) or value.bank not in annotation.banks:
                banks = " | ".join(sorted(bank.name for bank in annotation.banks))
                raise ValueError(f"{name} requires a view in {banks}")
            elif value.whole_slot:
                slots.append(parameter)
            else:
                match_view(value, annotation, dimensions, name)
            bound[name] = value
        # Concrete slices bind the logical dimensions before a bare slot is sized.
        known_extents = dimensions.copy()
        for parameter in slots:
            name = parameter.name
            value = bound[name]
            annotation = parameter.annotation
            shape = annotation.layout.shape
            if len(shape) != len(value.shape):
                raise ValueError(f"{name} has the wrong tile rank")
            active = tuple(
                known_extents.get(dim, size) if isinstance(dim, Dimension) else dim
                for dim, size in zip(shape, value.shape, strict=True)
            )
            value = value.with_shape(active)
            match_view(value, annotation, dimensions, name)
            bound[name] = value
        return bound, dimensions


def match_view(
    view: View, annotation: LocatedType, dimensions: dict[Dimension, int], name: str
) -> None:
    shape = annotation.layout.shape
    if view.bank not in annotation.banks or len(view.shape) != len(shape):
        raise ValueError(f"{name} does not match its declared tile bank and rank")
    for dim, size in zip(shape, view.shape, strict=True):
        expected = (
            dimensions.setdefault(dim, size) if isinstance(dim, Dimension) else dim
        )
        if size != expected:
            raise ValueError(f"{name} has extent {size}, expected {expected}")
