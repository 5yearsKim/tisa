"""Prove output-stationary tiled integer matrix multiplication by induction."""

from collections.abc import Mapping
from dataclasses import dataclass

import z3

from ..dtype import IntegerType
from ..goals.definition import Condition
from ..nodes import (
    BankAccess,
    Binary,
    Call,
    Cast,
    Constant,
    Element,
    Expression,
    Name,
    Slice,
    Sum,
    TileLiteral,
)
from ..schedules.definition import (
    Invocation,
    Local,
    Loop,
    Overwrite,
    ScheduleDefinition,
    StateFieldReference,
    Statement,
)
from ..schedules.evaluation import TileSlot
from ..states.definition import Dimension, StateFieldType
from .shape_domain import (
    Index,
    choose,
    constant_integer,
    index_expression,
)
from .shape_proof import ShapeProof, TensorRegion
from .symbolic_execution import VerificationInconclusive


def unsupported(detail: str) -> VerificationInconclusive:
    return VerificationInconclusive(f"symbolic matmul requires {detail}")


def extent(size: int | Dimension) -> Constant | Name:
    return Name(size.name) if isinstance(size, Dimension) else Constant(size)


@dataclass(frozen=True)
class Instruction:
    fields: Mapping[str, StateFieldType]
    values: Mapping[str, Index]
    operands: Mapping[str, TileSlot]
    target: BankAccess
    value: Expression
    write_bounds: tuple[BankAccess, ...]

    def index(self, node: Expression) -> Index:
        return index_expression(node, self.values, {})

    def tile(self, access: BankAccess) -> TileSlot:
        layout = self.fields[access.bank].shape or ()
        index = constant_integer(self.index(access.selector))
        if (
            len(layout) not in (2, 3)
            or index is None
            or not 0 <= index < slot_count(layout)
        ):
            raise unsupported("a valid fixed tile slot")
        slot = TileSlot(access.bank, index)
        if (
            isinstance(access.selector, Name)
            and self.operands.get(access.selector.name, slot) != slot
        ):
            raise unsupported("a tile operand from the selected bank")
        return slot


def slot_count(layout: tuple[int, ...]) -> int:
    return layout[0] if len(layout) == 3 else 1


def resize(
    expression: Expression, operation: str
) -> tuple[BankAccess, Expression, Expression]:
    match expression:
        case Call(
            name,
            (BankAccess() as tile, Call("scalar", (rows,)), Call("scalar", (columns,))),
        ) if name == operation:
            return tile, rows, columns
    raise unsupported(f"a {operation} instruction")


class MatmulProof(ShapeProof):
    def prove(self) -> None:
        self.require_shape()
        left, right = self.inputs.values()
        (output,) = self.outputs.values()
        height, depth = left.shape
        _, width = right.shape

        bindings, statements = self.locals(self.schedule.body, self.dimensions)
        if len(statements) != 2 or not isinstance(statements[0], Overwrite):
            raise unsupported("scratch tile declarations followed by the output loops")
        overwrite, rows_loop = statements
        allowed = set()
        for location in overwrite.locations:
            if (
                isinstance(location, StateFieldReference)
                and location.name in self.fields
            ):
                allowed.add(location.name)
            elif isinstance(location, Name) and isinstance(
                bindings.get(location.name), TileSlot
            ):
                allowed.add(bindings[location.name])
            else:
                raise unsupported("explicit scratch bank or tile overwrite permissions")

        row, row_step, rows, row_domain, bindings, statements = self.loop(
            rows_loop, bindings, height, self.true
        )
        if len(statements) != 1:
            raise unsupported("two nested output tile loops")
        col, col_step, cols, output_domain, bindings, statements = self.loop(
            statements[0], bindings, width, row_domain
        )
        if len(statements) != 3:
            raise unsupported(
                "one accumulator reset, one reduction loop, and one store"
            )
        reset, reduction, store = statements
        zero = self.instruction(reset, bindings, output_domain)
        if (
            not isinstance(zero.value, TileLiteral)
            or zero.write_bounds
            or len(zero.value.rows) != row_step
            or any(len(row) != col_step or any(row) for row in zero.value.rows)
        ):
            raise unsupported("a zero reset for the whole output tile")
        accumulator = zero.tile(zero.target)
        dtype = self.fields[output.bank].dtype
        self.check_tile(accumulator, (row_step, col_step), dtype, allowed)

        k, k_step, inner, k_domain, reduction_bindings, reduction_body = self.loop(
            reduction, bindings, depth, output_domain
        )
        if len(reduction_body) != 3:
            raise unsupported("two padded loads followed by one multiply-accumulate")
        load_a, load_b, accumulate = (
            self.instruction(statement, reduction_bindings, k_domain)
            for statement in reduction_body
        )
        a = self.load(
            load_a, left, (row, k, rows, inner), (row_step, k_step), allowed, k_domain
        )
        b = self.load(
            load_b, right, (k, col, inner, cols), (k_step, col_step), allowed, k_domain
        )
        if len({a, b, accumulator}) != 3:
            raise unsupported("disjoint input and accumulator scratch tiles")
        self.accumulate(accumulate, accumulator, a, b, dtype)
        self.store(
            self.instruction(store, bindings, output_domain),
            output,
            (row, col, rows, cols),
            accumulator,
            output_domain,
        )
        self.prove_wrap_invariant(dtype)

    @staticmethod
    def check_schedule(schedule: ScheduleDefinition) -> None:
        if schedule.tile_ir_only:
            raise unsupported("direct ISA calls")
        goal = schedule.goal
        if (
            goal.preconditions
            or len(goal.inputs) != 2
            or len(goal.outputs) != 1
            or len(goal.postconditions) != 1
            or any(
                len(tensor.layout.shape) != 2
                for tensor in (*goal.inputs, *goal.outputs)
            )
        ):
            raise unsupported("a rank-two dot-product goal")
        left, right = goal.inputs
        (output,) = goal.outputs
        m, k = left.layout.shape
        right_k, n = right.layout.shape
        (condition,) = goal.postconditions
        if k != right_k or output.layout.shape != (m, n) or len(condition.loops) != 2:
            raise unsupported("matching matrix dimensions")
        (i, _), (j, _) = condition.loops
        result = condition.predicate.right
        if not isinstance(result, Cast) or not isinstance(result.operand, Sum):
            raise unsupported("a wrapped sum of products")
        reduction = result.operand.index
        a = Element(left.name, (Name(i), Name(reduction)))
        b = Element(right.name, (Name(reduction), Name(j)))
        expected = Condition(
            ((i, extent(m)), (j, extent(n))),
            Binary(
                Element(output.name, (Name(i), Name(j))),
                "==",
                Cast(
                    Sum(reduction, extent(k), Binary(a, "*", b)),
                    output.layout.dtype,
                    "wrap",
                ),
            ),
        )
        if condition != expected:
            raise unsupported("the dot-product contract with one final wrapping cast")

    def locals(
        self, body: tuple[Statement, ...], bindings: Mapping[str, Index | TileSlot]
    ) -> tuple[dict[str, Index | TileSlot], tuple[Statement, ...]]:
        values = dict(bindings)
        for position, statement in enumerate(body):
            if not isinstance(statement, Local):
                return values, body[position:]
            node = statement.value
            if isinstance(node, BankAccess):
                index = constant_integer(self.index(node.selector, values))
                shape = self.fields[node.bank].shape or ()
                if (
                    len(shape) not in (2, 3)
                    or index is None
                    or not 0 <= index < slot_count(shape)
                ):
                    raise unsupported("valid fixed scratch tile indices")
                values[statement.name] = TileSlot(node.bank, index)
            else:
                values[statement.name] = self.index(node, values)
        return values, ()

    def index(
        self, node: Expression, bindings: Mapping[str, Index | TileSlot]
    ) -> Index:
        scalars = {
            name: value
            for name, value in bindings.items()
            if not isinstance(value, TileSlot)
        }
        try:
            return index_expression(node, scalars, self.bases)
        except KeyError as error:
            raise unsupported(f"a scalar index expression for {node}") from error

    def loop(
        self,
        statement: Statement,
        bindings: Mapping[str, Index | TileSlot],
        size: Index,
        domain: z3.BoolRef,
    ) -> tuple[
        z3.ArithRef,
        int,
        Index,
        z3.BoolRef,
        dict[str, Index | TileSlot],
        tuple[Statement, ...],
    ]:
        if not isinstance(statement, Loop):
            raise unsupported("a rectangular loop nest")
        step = (
            1
            if statement.step is None
            else constant_integer(self.index(statement.step, bindings))
        )
        if step is None or step <= 0:
            raise unsupported("positive constant tile sizes")
        self.require(self.index(statement.start, bindings) == 0, domain)
        self.require(self.index(statement.stop, bindings) == size, domain)
        index = z3.FreshInt(statement.index, ctx=self.context)
        active = choose(index + step <= size, step, size - index)
        iteration = z3.And(domain, index >= 0, index < size, index % step == 0)
        values, body = self.locals(statement.body, {**bindings, statement.index: index})
        return index, step, active, iteration, values, body

    def instruction(
        self,
        statement: Statement,
        bindings: Mapping[str, Index | TileSlot],
        domain: z3.BoolRef,
    ) -> Instruction:
        if not isinstance(statement, Invocation):
            raise unsupported("direct instructions inside each tile")
        definition = self.schedule.isa._instructions[statement.name]
        if (
            definition.branches
            or definition.clobbered_banks
            or len(definition.equations) != 1
        ):
            raise unsupported("single-equation instructions with explicit writes")
        target, expression = definition.equations[0]
        if not isinstance(target, BankAccess) or not isinstance(
            expression, (BankAccess, Call, Cast, TileLiteral)
        ):
            raise unsupported("a direct tile equation")
        values = {}
        slots = {}
        for name, node in zip(definition.operands, statement.operands, strict=True):
            if isinstance(node, Name) and isinstance(
                slot := bindings.get(node.name), TileSlot
            ):
                slots[name] = slot
                value = slot.index
            elif isinstance(node, (Name, Constant, Binary, Call)):
                value = self.index(node, bindings)
            else:
                raise unsupported("scalar operands and named scratch tiles")
            values[name] = value
        self.require_operands(definition, values, domain)
        return Instruction(
            self.fields,
            values,
            slots,
            target,
            expression,
            tuple(definition.write_bounds),
        )

    def check_tile(
        self,
        slot: TileSlot,
        shape: tuple[int, int],
        dtype: IntegerType,
        allowed: set[str | TileSlot],
    ) -> None:
        layout = self.fields[slot.bank]
        if layout.shape[-2:] != shape or layout.dtype != dtype:
            raise unsupported("tile storage matching the operation's shape and dtype")
        if slot not in allowed and slot.bank not in allowed:
            raise unsupported(
                f"overwrite permission for scratch tile {slot.bank}[{slot.index}]"
            )

    def grid(
        self,
        instruction: Instruction,
        access: BankAccess,
        region: TensorRegion,
        rectangle: tuple[Index, Index, Index, Index],
        domain: z3.BoolRef,
    ) -> tuple[Index, Index]:
        match access:
            case BankAccess(bank, Call("grid", (offset, rows, columns, stride))) if (
                bank == region.bank
            ):
                row, col, height, width = rectangle
                element_bytes = self.fields[bank].dtype.bytes
                start = region.address((row, col))
                end = region.address((row + height - 1, col + width - 1)) + 1
                for node, expected in (
                    (offset, start * element_bytes),
                    (rows, height),
                    (columns, width),
                    (stride, region.shape[1] * element_bytes),
                ):
                    self.require(instruction.index(node) == expected, domain)
                return start, end
        raise unsupported("a rectangular grid in the corresponding tensor bank")

    def load(
        self,
        instruction: Instruction,
        region: TensorRegion,
        rectangle: tuple[Index, Index, Index, Index],
        tile_shape: tuple[int, int],
        allowed: set[str | TileSlot],
        domain: z3.BoolRef,
    ) -> TileSlot:
        if instruction.write_bounds:
            raise unsupported("padded loads with a single explicit scratch write")
        source, rows, columns = resize(instruction.value, "pad_tile")
        self.grid(instruction, source, region, rectangle, domain)
        slot = instruction.tile(instruction.target)
        self.check_tile(slot, tile_shape, self.fields[region.bank].dtype, allowed)
        self.require(instruction.index(rows) == tile_shape[0], domain)
        self.require(instruction.index(columns) == tile_shape[1], domain)
        return slot

    def accumulate(
        self,
        instruction: Instruction,
        accumulator: TileSlot,
        left: TileSlot,
        right: TileSlot,
        dtype: IntegerType,
    ) -> None:
        match instruction.value:
            case Cast(
                Binary(
                    BankAccess() as previous,
                    "+",
                    Call("matmul_int", (BankAccess() as a, BankAccess() as b)),
                ),
                cast_dtype,
                "wrap",
            ) if cast_dtype == dtype:
                if (
                    not instruction.write_bounds
                    and instruction.tile(instruction.target) == accumulator
                    and instruction.tile(previous) == accumulator
                    and instruction.tile(a) == left
                    and instruction.tile(b) == right
                ):
                    return
        raise unsupported(
            "a wrapping update using the accumulator and both loaded tiles"
        )

    def store(
        self,
        instruction: Instruction,
        output: TensorRegion,
        rectangle: tuple[Index, Index, Index, Index],
        accumulator: TileSlot,
        domain: z3.BoolRef,
    ) -> None:
        source, rows, columns = resize(instruction.value, "crop_tile")
        if instruction.tile(source) != accumulator:
            raise unsupported("a store from the accumulator")
        self.require(instruction.index(rows) == rectangle[2], domain)
        self.require(instruction.index(columns) == rectangle[3], domain)
        start, end = self.grid(
            instruction, instruction.target, output, rectangle, domain
        )
        if instruction.write_bounds:
            match instruction.write_bounds:
                case (BankAccess(bank, Slice(lower, upper)),) if bank == output.bank:
                    lo, hi = instruction.index(lower), instruction.index(upper)
                    self.require(lo >= 0, domain)
                    self.require(hi <= self.fields[bank].shape[0], domain)
                    self.require(lo <= start, domain)
                    self.require(end <= hi, domain)
                case _:
                    raise unsupported("one flat write footprint for the store")

    def prove_wrap_invariant(self, dtype: IntegerType) -> None:
        # For every active output cell the reset establishes an empty prefix.
        # Each padded tile contributes exactly [k, min(k + step, K)), so those
        # consecutive intervals partition [0, K). The crop writes the final
        # prefix, and the two output loops likewise partition the output.
        minimum, maximum = dtype.bounds
        modulus = maximum - minimum + 1
        prefix = z3.FreshInt("dot_prefix", ctx=self.context)
        contribution = z3.FreshInt("tile_dot", ctx=self.context)
        wrapped = (prefix - minimum) % modulus + minimum
        self.require(
            (wrapped + contribution - minimum) % modulus
            == (prefix + contribution - minimum) % modulus,
            self.true,
        )
