"""Prove independent element copies over symbolic loop and shape domains."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import z3

from ..goals.definition import Condition
from ..nodes import BankAccess, Element, Expression, Slice
from ..schedules.definition import (
    Conditional,
    Invocation,
    Local,
    Loop,
    ScheduleDefinition,
    Statement,
    UnrolledIterations,
)
from .shape_domain import (
    Index,
    constant_integer,
    index_condition,
    index_expression,
)
from .shape_proof import ShapeProof, TensorRegion
from .symbolic_execution import VerificationInconclusive


@dataclass(frozen=True)
class Copy:
    domain: z3.BoolRef
    indices: tuple[z3.ArithRef, ...]
    source_bank: str
    source: Index
    target_bank: str
    target: Index


class PointwiseProof(ShapeProof):
    @staticmethod
    def check_schedule(schedule: ScheduleDefinition) -> None:
        if schedule.goal.preconditions or schedule.tile_ir_only:
            raise VerificationInconclusive(
                "pointwise proof requires a direct copy schedule"
            )
        for condition in schedule.goal.postconditions:
            predicate = condition.predicate
            if not (
                predicate.op == "=="
                and isinstance(predicate.left, Element)
                and isinstance(predicate.right, Element)
            ):
                raise VerificationInconclusive(
                    "pointwise proof requires output-to-input equalities"
                )

    def prove(self) -> None:
        self.require_shape()
        copies = tuple(self.expand(self.schedule.body, self.dimensions, self.true, ()))
        # Reads observe entry values because writes are confined to the disjoint
        # output placements. Every possible writer must satisfy the contract.
        for copy in copies:
            for regions, bank, index in (
                (self.inputs, copy.source_bank, copy.source),
                (self.outputs, copy.target_bank, copy.target),
            ):
                self.require(
                    z3.Or(
                        self.false,
                        *(
                            region.contains(index)
                            for region in regions.values()
                            if region.bank == bank
                        ),
                    ),
                    copy.domain,
                )
        for region in self.outputs.values():
            address = z3.FreshInt("output", ctx=self.context)
            writers = []
            for copy in copies:
                if copy.target_bank == region.bank:
                    writes_here = z3.And(copy.domain, copy.target == address)
                    writers.append(
                        z3.Exists(copy.indices, writes_here)
                        if copy.indices
                        else writes_here
                    )
            self.require(z3.Or(self.false, *writers), region.contains(address))
        for condition in self.schedule.goal.postconditions:
            self.prove_condition(condition, copies)

    def expand(
        self,
        statements: Iterable[Statement],
        bindings: Mapping[str, Index],
        domain: z3.BoolRef,
        indices: tuple[z3.ArithRef, ...],
    ) -> Iterable[Copy]:
        values = dict(bindings)

        def evaluate(node: Expression) -> Index:
            return index_expression(node, values, self.bases)

        for statement in statements:
            match statement:
                case Local(name, value):
                    values[name] = evaluate(value)
                case Loop() | UnrolledIterations():
                    start, stop = evaluate(statement.start), evaluate(statement.stop)
                    step = (
                        1
                        if statement.step is None
                        else constant_integer(evaluate(statement.step))
                    )
                    if step is None or step == 0:
                        raise VerificationInconclusive(
                            "symbolic loops require a nonzero constant step"
                        )
                    index = z3.FreshInt(statement.index, ctx=self.context)
                    lower, upper = (
                        (start <= index, index < stop)
                        if step > 0
                        else (start >= index, index > stop)
                    )
                    iteration = z3.And(
                        domain, lower, upper, (index - start) % abs(step) == 0
                    )
                    if isinstance(statement, UnrolledIterations):
                        distance = index - start if step > 0 else start - index
                        iteration = z3.And(
                            iteration, distance < statement.factor * abs(step)
                        )
                    yield from self.expand(
                        statement.body,
                        {**values, statement.index: index},
                        iteration,
                        (*indices, index),
                    )
                case Conditional(condition, when_true, when_false):
                    holds = index_condition(condition, values, self.bases)
                    yield from self.expand(
                        when_true, values, z3.And(domain, holds), indices
                    )
                    yield from self.expand(
                        when_false,
                        values,
                        z3.And(domain, z3.Not(holds, ctx=self.context)),
                        indices,
                    )
                case Invocation(name, operands):
                    yield self.copy(
                        name, tuple(map(evaluate, operands)), domain, indices
                    )
                case _:
                    raise VerificationInconclusive(
                        f"unsupported statement in pointwise proof: {type(statement).__name__}"
                    )

    def copy(
        self,
        name: str,
        operands: tuple[Index, ...],
        domain: z3.BoolRef,
        indices: tuple[z3.ArithRef, ...],
    ) -> Copy:
        definition = self.schedule.isa._instructions[name]
        if (
            definition.branches
            or definition.clobbered_banks
            or definition.write_bounds
            or len(definition.equations) != 1
        ):
            raise VerificationInconclusive(f"{name} is outside the element-copy proof")
        target, source = definition.equations[0]
        if not isinstance(source, BankAccess):
            raise VerificationInconclusive(
                f"{name} does not copy a single bank element"
            )
        source_type, target_type = self.fields[source.bank], self.fields[target.bank]
        if (
            len(source_type.shape or ()) != 1
            or len(target_type.shape or ()) != 1
            or source_type.dtype != target_type.dtype
        ):
            raise VerificationInconclusive(
                f"{name} does not copy between matching flat banks"
            )
        values = dict(zip(definition.operands, operands, strict=True))
        self.require_operands(definition, values, domain)

        def index(access: BankAccess) -> Index:
            selector = access.selector
            if isinstance(selector, Slice):
                start = index_expression(selector.start, values, {})
                stop = index_expression(selector.stop, values, {})
                self.require(start + 1 == stop, domain)
                return start
            return index_expression(selector, values, {})

        return Copy(
            domain, indices, source.bank, index(source), target.bank, index(target)
        )

    def prove_condition(self, condition: Condition, copies: tuple[Copy, ...]) -> None:
        predicate = condition.predicate
        left, right = predicate.left, predicate.right
        if isinstance(right, Element) and right.name in self.outputs:
            left, right = right, left
        if (
            not isinstance(left, Element)
            or not isinstance(right, Element)
            or left.name not in self.outputs
            or right.name not in self.inputs
        ):
            raise VerificationInconclusive(
                "pointwise proof requires output-to-input equalities"
            )
        bindings: dict[str, Index] = dict(self.dimensions)
        domain = self.true
        for name, bound in condition.loops:
            stop = index_expression(bound, bindings, self.bases)
            index = z3.FreshInt(name, ctx=self.context)
            domain = z3.And(domain, 0 <= index, index < stop)
            bindings[name] = index
        target_region, source_region = self.outputs[left.name], self.inputs[right.name]

        def address(element: Element, region: TensorRegion) -> Index:
            coordinates = tuple(
                index_expression(node, bindings, self.bases) for node in element.indices
            )
            for coordinate, size in zip(coordinates, region.shape, strict=True):
                self.require(z3.And(domain, 0 <= coordinate, coordinate < size), domain)
            return region.address(coordinates)

        destination, source = (
            address(left, target_region),
            address(right, source_region),
        )
        for copy in copies:
            if copy.target_bank == target_region.bank:
                self.require(
                    z3.And(
                        self.true,
                        copy.source == source,
                        copy.source_bank == source_region.bank,
                    ),
                    z3.And(domain, copy.domain, destination == copy.target),
                )
