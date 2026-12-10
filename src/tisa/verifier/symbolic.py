"""Prove symbolic schedule effects against the independently lowered contract."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod

import z3

from ..dtype import FloatingType
from ..nodes import Binary, Cast, Element, Expression, Sum, element_name
from ..schedules.definition import ScheduleDefinition
from ..schedules.evaluation import PlacedTensor, place_tensors
from .dataflow import Dataflow
from .events import Accumulate, ScheduleEvents, Write, before
from .shape_domain import (
    Cell,
    Index,
    ShapeDomain,
    constant_integer,
    index_expression,
    number,
)
from .symbolic_executor import VerificationInconclusive


@dataclass(frozen=True)
class Contribution:
    event: Write
    matches: z3.BoolRef


class SymbolicVerification:
    def __init__(self, schedule: ScheduleDefinition) -> None:
        if any(
            isinstance(field.dtype, FloatingType)
            for field in schedule.isa.state_fields.values()
        ):
            raise VerificationInconclusive(
                "symbolic verification of floating-point state is unavailable"
            )
        if schedule.contract.preconditions:
            raise VerificationInconclusive(
                "symbolic verification requires shape-only preconditions"
            )
        self.schedule = schedule
        self.domain = ShapeDomain(schedule)
        self.inputs = {
            tensor.name: self.domain.tensors[tensor.name]
            for tensor in schedule.contract.inputs
        }
        self.outputs = {
            tensor.name: self.domain.tensors[tensor.name]
            for tensor in schedule.contract.outputs
        }
        lowering = ScheduleEvents(schedule, self.domain)
        self.flow = Dataflow(self.domain, lowering.lower())
        d = self.domain
        for write in self.flow.writes:
            allowed = d.any(
                *(region.contains(write.target) for region in self.outputs.values()),
                *(
                    lowering.contains(region, write.target)
                    for region in lowering.overwrites
                ),
            )
            d.admit(
                allowed,
                write.guard,
                "symbolic verification requires writes confined to outputs and declared scratch",
            )
            d.admit(
                d.negate(
                    d.any(
                        *(
                            region.contains(write.target)
                            for region in self.inputs.values()
                        )
                    )
                ),
                write.guard,
                "symbolic verification requires immutable input tensors",
            )

    def prove(self) -> None:
        d = self.domain
        for name, region in self.outputs.items():
            cell = Cell(region.bank, d.integer("output"))
            d.require(
                d.any(
                    *(
                        write.exists(write.target.matches(cell))
                        for write in self.flow.to_bank(cell.bank)
                    )
                ),
                region.contains(cell),
                f"schedule left {name} output unwritten",
            )
        for condition in self.schedule.contract.postconditions:
            predicate = condition.predicate
            if (
                predicate.op != "=="
                or not isinstance(predicate.left, Element)
                or predicate.left.name not in self.outputs
            ):
                raise VerificationInconclusive(
                    "symbolic verification requires output equalities"
                )
            for values, guard in self.contract_instances(
                condition.loops, d.dimensions, d.true
            ):
                target = self.element(predicate.left, values, guard)
                for store, last in self.flow.latest(target, None):
                    when = d.all(guard, store.guard, last)
                    if (
                        isinstance(predicate.right, Element)
                        and predicate.right.name in self.inputs
                    ):
                        self.copy(predicate.left, predicate.right, values, store, when)
                    elif isinstance(predicate.right, Cast) and isinstance(
                        predicate.right.operand, Sum
                    ):
                        self.reduction(
                            predicate.left, predicate.right, values, store, when
                        )
                    elif d.find(when) is not None:
                        raise VerificationInconclusive(
                            "unsupported symbolic contract expression"
                        )

    def contract_instances(
        self,
        loops: tuple[tuple[str, Expression], ...],
        values: Mapping[str, Index],
        guard: z3.BoolRef,
    ) -> Iterator[tuple[Mapping[str, Index], z3.BoolRef]]:
        if not loops:
            yield values, guard
            return
        d = self.domain
        (name, upper), *rest = loops
        stop = index_expression(upper, values, {})
        count = constant_integer(stop)
        if count is not None and count <= 8:
            for index in range(count):
                yield from self.contract_instances(
                    tuple(rest), {**values, name: index}, guard
                )
        else:
            index = d.integer(name)
            yield from self.contract_instances(
                tuple(rest),
                {**values, name: index},
                d.all(guard, 0 <= index, index < stop),
            )

    def element(
        self,
        element: Element,
        values: Mapping[str, Index],
        guard: z3.BoolRef,
    ) -> Cell:
        d = self.domain
        region = d.tensors[element.name]
        coordinates = tuple(
            index_expression(index, values, {}) for index in element.indices
        )
        for coordinate, size in zip(coordinates, region.shape, strict=True):
            d.require(
                d.all(0 <= coordinate, coordinate < size),
                guard,
                f"contract reads outside {element}",
            )
        return region.cell(coordinates)

    def copy(
        self,
        output: Element,
        source: Element,
        values: Mapping[str, Index],
        store: Write,
        when: z3.BoolRef,
    ) -> None:
        d = self.domain
        wanted = self.element(source, values, when)
        if isinstance(store.value, Cell):
            origins = self.flow.origins(store.value, store.order)
            d.admit(
                d.any(
                    origins.zero(),
                    *(origins.from_input(region) for region in self.inputs.values()),
                ),
                when,
                "copy needs an input origin or a zero write",
            )
            equal = origins.from_input(self.inputs[source.name], wanted)
        elif type(store.value) is int and store.value == 0:
            equal = False
        else:
            d.admit(False, when, "output is outside the symbolic copy fragment")
            return
        model = d.find(d.all(when, d.negate(equal)))
        if model is not None:
            self.mismatch(model, output, values, {source.name: wanted.index}, 1, 0)

    def reduction(
        self,
        output: Element,
        expression: Cast,
        values: Mapping[str, Index],
        store: Write,
        when: z3.BoolRef,
    ) -> None:
        d = self.domain
        if d.find(when) is None:
            return
        reduction = expression.operand
        term = reduction.term
        if (
            not isinstance(store.value, Cell)
            or expression.overflow != "wrap"
            or expression.dtype
            != self.schedule.isa.state_fields[store.target.bank].dtype
            or not isinstance(term, Binary)
            or term.op != "*"
            or not isinstance(term.left, Element)
            or not isinstance(term.right, Element)
            or term.left.name == term.right.name
            or term.left.name not in self.inputs
            or term.right.name not in self.inputs
        ):
            raise VerificationInconclusive(
                "symbolic reduction requires a wrapped sum of products of two inputs and an accumulator store"
            )

        source = store.value
        d.admit(
            d.any(
                *(
                    write.exists(last)
                    for write, last in self.flow.latest(
                        source, store.order, include_updates=False
                    )
                    if type(write.value) is int and write.value == 0
                )
            ),
            when,
            "accumulator needs a reaching zero initialization",
        )
        left_region, right_region = (
            self.inputs[term.left.name],
            self.inputs[term.right.name],
        )
        left = Cell(left_region.bank, d.integer("left_input"))
        right = Cell(right_region.bank, d.integer("right_input"))
        expected_index = d.integer(reduction.index)
        upper = index_expression(reduction.upper, values, {})
        in_range = d.all(0 <= expected_index, expected_index < upper)
        bindings = {**values, reduction.index: expected_index}
        contract_left = self.element(term.left, bindings, d.all(when, in_range))
        contract_right = self.element(term.right, bindings, d.all(when, in_range))
        expected_pair = d.all(
            in_range, contract_left.matches(left), contract_right.matches(right)
        )
        contract = z3.Exists(expected_index, expected_pair)
        other_index = d.integer("other_contract_term")
        other_pair = z3.substitute(expected_pair, (expected_index, other_index))
        d.admit(
            d.negate(d.all(expected_pair, other_pair, expected_index != other_index)),
            when,
            "contract reduction may repeat an input pair",
        )

        contributions = []
        for event in self.flow.to_bank(source.bank):
            update = event.value
            if not isinstance(update, Accumulate):
                continue
            reaches = d.all(
                event.target.matches(source),
                before(d, event.order, store.order),
                d.negate(
                    self.flow.intervening(
                        source, event.order, store.order, include_updates=False
                    )
                ),
            )
            active = d.all(when, event.guard, reaches)
            d.admit(
                update.dtype == expression.dtype,
                active,
                "accumulator and contract moduli differ",
            )
            for product in update.products:
                a = self.flow.origins(product.left, event.order)
                b = self.flow.origins(product.right, event.order)
                d.admit(
                    d.all(
                        d.any(
                            a.zero(),
                            a.from_input(left_region),
                            a.from_input(right_region),
                        ),
                        d.any(
                            b.zero(),
                            b.from_input(left_region),
                            b.from_input(right_region),
                        ),
                        d.any(
                            a.zero(),
                            b.zero(),
                            d.all(
                                a.from_input(left_region), b.from_input(right_region)
                            ),
                            d.all(
                                a.from_input(right_region), b.from_input(left_region)
                            ),
                        ),
                    ),
                    active,
                    "MAC operands need input origins or literal-zero padding",
                )
                pair = d.any(
                    d.all(
                        a.from_input(left_region, left),
                        b.from_input(right_region, right),
                    ),
                    d.all(
                        a.from_input(right_region, right),
                        b.from_input(left_region, left),
                    ),
                )
                contributions.append(Contribution(event, d.all(reaches, pair)))

        self.require_unique(contributions, when)
        actual = d.any(*(item.event.exists(item.matches) for item in contributions))
        selected = {term.left.name: left.index, term.right.name: right.index}
        for item in contributions:
            model = d.find(d.all(when, item.event.guard, item.matches, d.negate(contract)))
            if model is not None:
                self.mismatch(model, output, values, selected, 0, 1)
        model = d.find(d.all(when, expected_pair, d.negate(actual)))
        if model is not None:
            self.mismatch(model, output, values, selected, 1, 0)

    def require_unique(
        self, contributions: list[Contribution], when: z3.BoolRef
    ) -> None:
        d = self.domain
        for pos, first in enumerate(contributions):
            for second in contributions[pos:]:
                # Rename the free event variables while leaving nested binders
                # and the final store's variables untouched.
                fresh_event = second.event.fresh()
                pairs = tuple(
                    zip(second.event.variables, fresh_event.variables, strict=True)
                )
                matches = z3.substitute(second.matches, *pairs)
                same_term = first is second
                distinct = (
                    d.any(
                        before(d, first.event.order, fresh_event.order),
                        before(d, fresh_event.order, first.event.order),
                    )
                    if same_term
                    else True
                )
                d.admit(
                    d.negate(
                        d.all(
                            first.event.guard,
                            first.matches,
                            fresh_event.guard,
                            matches,
                            distinct,
                        )
                    ),
                    when,
                    "symbolic reduction may repeat an input pair",
                )

    def mismatch(
        self,
        model: z3.ModelRef,
        output: Element,
        values: Mapping[str, Index],
        selected: Mapping[str, Index],
        expected: int,
        actual: int,
    ) -> None:
        shape = self.domain.shape(model)
        placements = place_tensors(self.schedule, shape)
        inputs = {}
        for name in self.inputs:
            region = placements[name]
            cells = [0] * prod(region.shape)
            if name in selected:
                cells[number(model, selected[name]) - region.base] = 1
            inputs[name] = PlacedTensor(region.bank, 0, region.shape).read(cells)
        coordinates = tuple(
            number(model, index_expression(index, values, {}))
            for index in output.indices
        )
        location = element_name(output.name, coordinates)
        raise ValueError(
            f"shape={shape}: counterexample at {location}: expected {expected}, got {actual}; inputs={inputs}"
        )


def prove_symbolic(schedule: ScheduleDefinition) -> None:
    SymbolicVerification(schedule).prove()
