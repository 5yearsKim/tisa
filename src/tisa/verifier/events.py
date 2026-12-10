"""Lower structured schedules and instruction equations to symbolic writes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import prod

import z3

from ..dtype import IntegerType
from ..evaluation import ConditionValue
from ..instructions.definition import GuardedWrite
from ..nodes import (
    BankAccess,
    Binary,
    Call,
    Cast,
    Constant,
    Expression,
    Name,
    Slice,
    TileLiteral,
)
from ..schedules.definition import (
    Conditional,
    Invocation,
    Local,
    Loop,
    Overwrite,
    ScheduleDefinition,
    StateFieldReference,
    Statement,
    UnrolledIterations,
)
from .shape_domain import (
    Cell,
    Index,
    ShapeDomain,
    constant_integer,
    index_condition,
    index_expression,
    linear_product,
)
from .symbolic_executor import VerificationInconclusive


@dataclass(frozen=True)
class Product:
    left: Cell
    right: Cell


@dataclass(frozen=True)
class Accumulate:
    previous: Cell
    products: tuple[Product, ...]
    dtype: IntegerType


Value = Cell | int | Accumulate


@dataclass(frozen=True)
class Write:
    variables: tuple[z3.ArithRef, ...]
    guard: z3.BoolRef
    order: tuple[Index, ...]
    target: Cell
    value: Value

    def exists(self, predicate: ConditionValue) -> z3.BoolRef:
        body = z3.simplify(self.guard & predicate)
        return z3.Exists(self.variables, body) if self.variables else body

    def fresh(self) -> Write:
        if not self.variables:
            return self
        variables = tuple(z3.FreshInt("event", ctx=v.ctx) for v in self.variables)
        substitutions = tuple(zip(self.variables, variables, strict=True))

        def rename(value: Index) -> Index:
            return value if type(value) is int else z3.substitute(value, *substitutions)

        def cell(value: Cell) -> Cell:
            return Cell(value.bank, rename(value.index))

        value = self.value
        if isinstance(value, Cell):
            value = cell(value)
        elif isinstance(value, Accumulate):
            value = Accumulate(
                cell(value.previous),
                tuple(Product(cell(p.left), cell(p.right)) for p in value.products),
                value.dtype,
            )
        return Write(
            variables,
            z3.substitute(self.guard, *substitutions),
            tuple(map(rename, self.order)),
            cell(self.target),
            value,
        )


def before(
    domain: ShapeDomain, first: tuple[Index, ...], second: tuple[Index, ...]
) -> z3.BoolRef:
    """Compare loop iteration ordinals and statement positions lexicographically."""
    earlier = domain.false
    for left, right in reversed(tuple(zip(first, second))):
        if type(left) is int and type(right) is int:
            if left != right:
                earlier = domain.all(left < right)
        else:
            earlier = domain.any(left < right, domain.all(left == right, earlier))
    return earlier


@dataclass(frozen=True)
class Region:
    bank: str
    offset: Index
    rows: Index
    columns: Index
    stride: Index

    def cell(self, row: Index, column: Index) -> Cell:
        return Cell(self.bank, self.offset + linear_product(row, self.stride) + column)


@dataclass(frozen=True)
class Tile:
    rows: Index
    columns: Index
    lane: Callable[[Index, Index, z3.BoolRef], Iterable[tuple[z3.BoolRef, Value]]]


Bindings = Mapping[str, Index]
Order = tuple[Index, ...]


class ScheduleEvents:
    def __init__(self, schedule: ScheduleDefinition, domain: ShapeDomain) -> None:
        self.schedule = schedule
        self.domain = domain
        self.fields = schedule.isa.state_fields
        self.overwrites: list[Region] = []

    def lower(self) -> tuple[Write, ...]:
        if self.schedule.tile_ir_only:
            raise VerificationInconclusive(
                "symbolic execution requires direct ISA calls"
            )
        return tuple(
            self.walk(self.schedule.body, self.domain.dimensions, {}, self.domain.true)
        )

    def walk(
        self,
        statements: Iterable[Statement],
        bindings: Bindings,
        tiles: Mapping[str, str],
        guard: z3.BoolRef,
        order: Order = (),
        variables: tuple[z3.ArithRef, ...] = (),
    ) -> Iterable[Write]:
        values, slots = dict(bindings), dict(tiles)
        d = self.domain

        def index(node: Expression) -> Index:
            return index_expression(node, values, d.bases)

        for position, statement in enumerate(statements):
            time = (*order, position)
            match statement:
                case Local(name, BankAccess(bank, selector)):
                    value = index(selector)
                    shape = self.fields[bank].shape or ()
                    count = shape[0] if len(shape) == 3 else 1
                    d.require(
                        d.all(len(shape) >= 2, 0 <= value, value < count),
                        guard,
                        f"invalid tile slot in {bank}",
                    )
                    values[name], slots[name] = value, bank
                case Local(name, value):
                    values[name] = index(value)
                    slots.pop(name, None)
                case Loop() | UnrolledIterations():
                    start, stop = index(statement.start), index(statement.stop)
                    step = (
                        1
                        if statement.step is None
                        else constant_integer(index(statement.step))
                    )
                    if step is None or step == 0:
                        raise VerificationInconclusive(
                            "symbolic loops require a nonzero constant step"
                        )
                    distance = constant_integer(stop - start)
                    count = None
                    if distance is not None:
                        distance = distance if step > 0 else -distance
                        count = max(0, (distance + abs(step) - 1) // abs(step))
                    if isinstance(statement, UnrolledIterations):
                        count = (
                            statement.factor
                            if count is None
                            else min(count, statement.factor)
                        )
                    if count is not None and count <= 8:
                        for ordinal in range(count):
                            value = start + ordinal * step
                            within = value < stop if step > 0 else value > stop
                            yield from self.walk(
                                statement.body,
                                {**values, statement.index: value},
                                slots,
                                d.all(guard, within),
                                (*time, ordinal),
                                variables,
                            )
                    else:
                        ordinal = d.integer(statement.index)
                        value = start + ordinal * step
                        within = value < stop if step > 0 else value > stop
                        limit = (
                            ordinal < statement.factor
                            if isinstance(statement, UnrolledIterations)
                            else True
                        )
                        yield from self.walk(
                            statement.body,
                            {**values, statement.index: value},
                            slots,
                            d.all(guard, ordinal >= 0, within, limit),
                            (*time, ordinal),
                            (*variables, ordinal),
                        )
                case Conditional(condition, when_true, when_false):
                    holds = index_condition(condition, values, d.bases)
                    for arm, condition in (
                        (when_true, holds),
                        (when_false, d.negate(holds)),
                    ):
                        yield from self.walk(
                            arm, values, slots, d.all(guard, condition), time, variables
                        )
                case Invocation(name, operands):
                    yield from self.instruction(
                        name, operands, index, slots, guard, time, variables
                    )
                case Overwrite(locations) if not order:
                    for location in locations:
                        if isinstance(location, StateFieldReference):
                            bank = location.name
                            self.overwrites.append(
                                Region(
                                    bank, 0, 1, prod(self.fields[bank].shape or ()), 0
                                )
                            )
                        elif isinstance(location, Name) and location.name in slots:
                            bank = slots[location.name]
                            region = self.access(
                                BankAccess(bank, location), index, slots, guard
                            )
                            self.overwrites.append(
                                Region(
                                    bank,
                                    region.offset,
                                    1,
                                    region.rows * region.columns,
                                    0,
                                )
                            )
                        else:
                            raise VerificationInconclusive(
                                "unsupported overwrite declaration"
                            )
                case _:
                    raise VerificationInconclusive(
                        f"unsupported symbolic schedule statement {type(statement).__name__}"
                    )

    def access(
        self,
        access: BankAccess,
        index: Callable[[Expression], Index],
        slots: Mapping[str, str],
        guard: z3.BoolRef,
    ) -> Region:
        d = self.domain
        bank, selector = access.bank, access.selector
        field = self.fields[bank]
        shape = field.shape or ()
        width = field.dtype.bytes
        match selector:
            case Call("grid", (offset, rows, columns, stride)) if shape:
                byte_offset, height, count, byte_stride = map(
                    index, (offset, rows, columns, stride)
                )
                d.require(
                    d.all(
                        byte_offset >= 0,
                        byte_offset % width == 0,
                        byte_stride % width == 0,
                        height > 0,
                        count > 0,
                        byte_stride >= count * width,
                    ),
                    guard,
                    f"invalid grid in bank {bank!r}",
                )
                offset = (
                    byte_offset // width
                    if type(byte_offset) is int
                    else byte_offset / width
                )
                stride = (
                    byte_stride // width
                    if type(byte_stride) is int
                    else byte_stride / width
                )
            case Slice(start, stop) if len(shape) == 1:
                offset, end = index(start), index(stop)
                d.require(
                    d.all(0 <= offset, offset <= end, end <= shape[0]),
                    guard,
                    f"slice exceeds bank {bank!r}",
                )
                height, count, stride = 1, end - offset, 0
            case Constant() | Name() | Binary():
                slot = index(selector)
                if isinstance(selector, Name) and selector.name in slots:
                    d.require(
                        slots[selector.name] == bank and len(shape) >= 2,
                        guard,
                        f"tile operand must select bank {bank!r}",
                    )
                capacity = shape[0] if len(shape) in (1, 3) else 1
                d.require(
                    d.all(0 <= slot, slot < capacity),
                    guard,
                    f"index exceeds bank {bank!r}",
                )
                height, count = shape[-2:] if len(shape) >= 2 else (1, 1)
                stride, offset = count, slot * height * count
            case _:
                raise VerificationInconclusive(f"unsupported bank selection {access}")
        end = offset + linear_product(height - 1, stride) + count
        d.require(end <= prod(shape), guard, f"access exceeds bank {bank!r}")
        return Region(bank, offset, height, count, stride)

    def instruction(
        self,
        name: str,
        operands: tuple[Expression, ...],
        schedule_index: Callable[[Expression], Index],
        slots: Mapping[str, str],
        guard: z3.BoolRef,
        order: Order,
        variables: tuple[z3.ArithRef, ...],
    ) -> Iterable[Write]:
        d = self.domain
        definition = self.schedule.isa._instructions[name]
        if (
            definition.branches
            or definition.clobbered_banks
            or len(definition.equations) != 1
        ):
            raise VerificationInconclusive(
                f"{name}: symbolic execution requires one equation without branches or clobbers"
            )
        values = dict(
            zip(definition.operands, map(schedule_index, operands), strict=True)
        )
        banks = {
            formal: slots[arg.name]
            for formal, arg in zip(definition.operands, operands, strict=True)
            if isinstance(arg, Name) and arg.name in slots
        }

        def index(node: Expression) -> Index:
            return index_expression(node, values, {})

        for formal, dtype in definition.operands.items():
            lo, hi = dtype.bounds
            d.require(
                d.all(lo <= values[formal], values[formal] <= hi),
                guard,
                f"{name}: operand {formal} exceeds {dtype}",
            )
        for predicate in definition.predicates:
            d.require(
                index_condition(predicate, values, {}),
                guard,
                f"{name}: operands must satisfy {predicate}",
            )

        # Footprints are evaluated at instruction entry, even for guarded writes.
        footprints = tuple(
            self.access(a, index, banks, guard) for a in definition.write_bounds
        )
        target, expression = definition.equations[0]
        if isinstance(expression, GuardedWrite):
            guard = d.all(guard, index_condition(expression.condition, values, {}))
            expression = expression.value
        dst = self.access(target, index, banks, guard)
        dtype = self.fields[dst.bank].dtype
        if isinstance(expression, Call) and expression.name == "scalar":
            d.require(
                len(self.fields[dst.bank].shape or ()) <= 1,
                guard,
                f"{name}: scalar assignment requires a scalar bank element",
            )
            if not (
                len(expression.arguments) == 1
                and isinstance(expression.arguments[0], Constant)
            ):
                raise VerificationInconclusive(
                    f"{name}: symbolic scalar assignment requires a literal"
                )
            value = expression.arguments[0].value
            tile = Tile(1, 1, lambda row, column, active: ((active, value),))
        else:
            tile = self.tile(expression, index, banks, guard, dtype)
        d.require(
            d.all(dst.rows == tile.rows, dst.columns == tile.columns),
            guard,
            f"{name}: result shape differs from destination",
        )

        row_vars = () if constant_integer(dst.rows) == 1 else (d.integer("row"),)
        col_vars = () if constant_integer(dst.columns) == 1 else (d.integer("column"),)
        row, column = (row_vars or (0,))[0], (col_vars or (0,))[0]
        guard = d.all(
            guard, 0 <= row, row < dst.rows, 0 <= column, column < dst.columns
        )
        cell = dst.cell(row, column)
        if footprints:
            d.require(
                d.any(*(self.contains(region, cell) for region in footprints)),
                guard,
                f"{name}: write outside declared footprint",
            )
        for enabled, value in tile.lane(row, column, guard):
            if isinstance(value, Accumulate):
                d.admit(
                    value.previous.matches(cell),
                    enabled,
                    f"{name}: accumulation reads a different cell",
                )
            if isinstance(value, int):
                lo, hi = dtype.bounds
                d.require(lo <= value <= hi, enabled, f"{name}: value outside {dtype}")
            yield Write((*variables, *row_vars, *col_vars), enabled, order, cell, value)

    def contains(self, region: Region, cell: Cell) -> ConditionValue:
        if region.bank != cell.bank:
            return False
        d = self.domain
        if constant_integer(region.rows) == 1:
            return d.all(
                region.offset <= cell.index, cell.index < region.offset + region.columns
            )
        row = d.integer("footprint_row")
        start = region.cell(row, 0).index
        return z3.Exists(
            row,
            d.all(
                0 <= row,
                row < region.rows,
                start <= cell.index,
                cell.index < start + region.columns,
            ),
        )

    def tile(
        self,
        expression: Expression,
        index: Callable[[Expression], Index],
        slots: Mapping[str, str],
        guard: z3.BoolRef,
        dtype: IntegerType,
    ) -> Tile:
        d = self.domain

        def access(node: BankAccess) -> Region:
            return self.access(node, index, slots, guard)

        match expression:
            case BankAccess():
                region = access(expression)
                if self.fields[region.bank].dtype != dtype:
                    raise VerificationInconclusive(
                        "symbolic copies require equal element types"
                    )
                return Tile(
                    region.rows,
                    region.columns,
                    lambda r, c, g: ((g, region.cell(r, c)),),
                )
            case TileLiteral(rows) if all(not any(row) for row in rows):
                return Tile(len(rows), len(rows[0]), lambda r, c, g: ((g, 0),))
            case Call(
                "crop_tile" | "pad_tile" as operation,
                (source, Call("scalar", (rows,)), Call("scalar", (columns,))),
            ):
                source_tile = self.tile(source, index, slots, guard, dtype)
                height, width = index(rows), index(columns)
                padding = operation == "pad_tile"
                fits = (
                    d.all(source_tile.rows <= height, source_tile.columns <= width)
                    if padding
                    else d.all(height <= source_tile.rows, width <= source_tile.columns)
                )
                d.require(
                    d.all(height > 0, width > 0, fits),
                    guard,
                    f"invalid {operation} dimensions",
                )

                def lane(
                    row: Index, column: Index, active: z3.BoolRef
                ) -> Iterable[tuple[z3.BoolRef, Value]]:
                    if padding:
                        inside = d.all(
                            row < source_tile.rows, column < source_tile.columns
                        )
                        yield d.all(active, d.negate(inside)), 0
                        active = d.all(active, inside)
                    yield from source_tile.lane(row, column, active)

                return Tile(height, width, lane)
            case Cast(
                Binary(
                    BankAccess() as previous,
                    "+",
                    Call(
                        "dot_int" | "matmul_int" as operation,
                        (BankAccess() as left, BankAccess() as right),
                    ),
                ),
                cast_dtype,
                "wrap",
            ) if cast_dtype == dtype:
                prior, a, b = map(access, (previous, left, right))
                if self.fields[prior.bank].dtype != dtype:
                    raise VerificationInconclusive(
                        "accumulator type differs from its wrapping cast"
                    )
                return self.accumulate(operation, prior, a, b, dtype, guard)
        raise VerificationInconclusive(
            f"unsupported symbolic instruction equation {expression}"
        )

    def accumulate(
        self,
        operation: str,
        prior: Region,
        left: Region,
        right: Region,
        dtype: IntegerType,
        guard: z3.BoolRef,
    ) -> Tile:
        d = self.domain
        height, depth, right_height, width = map(
            constant_integer, (left.rows, left.columns, right.rows, right.columns)
        )
        if None in (height, depth, right_height, width):
            raise VerificationInconclusive(
                f"{operation} requires fixed operand tile dimensions"
            )
        if operation == "dot_int":
            d.require(
                d.all(
                    height == right_height,
                    depth == width,
                    prior.rows == 1,
                    prior.columns == 1,
                ),
                guard,
                "incompatible dot_int tile dimensions",
            )
            products = tuple(
                Product(left.cell(r, c), right.cell(r, c))
                for r in range(height)
                for c in range(depth)
            )
            update = Accumulate(prior.cell(0, 0), products, dtype)
            return Tile(1, 1, lambda row, column, active: ((active, update),))

        d.require(
            d.all(depth == right_height, prior.rows == height, prior.columns == width),
            guard,
            "incompatible matmul_int tile dimensions",
        )

        def lane(
            row: Index, column: Index, active: z3.BoolRef
        ) -> Iterable[tuple[z3.BoolRef, Value]]:
            products = tuple(
                Product(left.cell(row, k), right.cell(k, column)) for k in range(depth)
            )
            yield active, Accumulate(prior.cell(row, column), products, dtype)

        return Tile(height, width, lane)
