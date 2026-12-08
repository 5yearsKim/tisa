"""Execute instruction equations over concrete or symbolic bank values."""

from __future__ import annotations

import struct
from collections.abc import Iterable, Mapping
from fractions import Fraction
from math import isfinite, isnan, prod

import z3

from ..dtype import FloatingType, IntegerType
from ..evaluation import ConditionValue, ScalarValue, call_arguments
from ..nodes import BankAccess, Binary, Cast, CastOverflow, Expression, TileLiteral
from ..schedules.evaluation import Operand
from ..states.access import Address
from ..states.definition import StateFieldType
from .definition import InstructionDefinition
from .operands import InstructionOperands


def check_element(value: ScalarValue, dtype: IntegerType | FloatingType) -> int | float:
    if isinstance(dtype, FloatingType):
        if type(value) is not float:
            raise ValueError(f"{value!r} is outside {dtype}")
        rounded = round_float(value, dtype)
        if rounded != value and not (isnan(rounded) and isnan(value)):
            raise ValueError(f"{value!r} is outside {dtype}")
        return value
    minimum, maximum = dtype.bounds
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{value!r} is outside {dtype}")
    return value


def round_float(value: int | float | Fraction, dtype: FloatingType) -> float:
    """Round once to an IEEE format using nearest, ties to even."""
    if isinstance(value, float) and (not isfinite(value) or value == 0):
        return value
    fraction = Fraction(value)
    exponent, significand = {16: (5, 11), 32: (8, 24), 64: (11, 53)}[dtype.bits]
    sort = z3.FPSort(exponent, significand)
    exact = z3.RealVal(f"{fraction.numerator}/{fraction.denominator}")
    rounded = z3.simplify(z3.fpToFP(z3.RNE(), exact, sort))
    bits = z3.simplify(z3.fpToIEEEBV(rounded)).as_long()
    formats = {16: "e", 32: "f", 64: "d"}
    return struct.unpack(">" + formats[dtype.bits], bits.to_bytes(dtype.bytes, "big"))[
        0
    ]


class Simulation:
    merge_scalar = None

    @classmethod
    def cast(
        cls,
        value: ScalarValue,
        dtype: IntegerType | FloatingType,
        overflow: CastOverflow,
    ) -> ScalarValue:
        if isinstance(dtype, FloatingType):
            return round_float(value, dtype)
        if isinstance(value, (float, Fraction)):
            value = int(value)
        minimum, maximum = dtype.bounds
        if overflow == "wrap":
            return cls._wrap(value, minimum, maximum - minimum + 1)
        return cls._saturate(value, minimum, maximum)

    @staticmethod
    def _wrap(value: ScalarValue, minimum: int, modulus: int) -> ScalarValue:
        return (value - minimum) % modulus + minimum

    @staticmethod
    def _saturate(value: ScalarValue, minimum: int, maximum: int) -> ScalarValue:
        return min(maximum, max(minimum, value))

    def __init__(self, fields: Mapping[str, StateFieldType] | type) -> None:
        self.fields = fields.__tisa_fields__ if isinstance(fields, type) else fields
        # A concrete nonzero initial state exposes accidental reliance on cleared tiles.
        self.banks = {
            name: [1.0 if isinstance(field.dtype, FloatingType) else 1]
            * prod(field.shape or ())
            for name, field in self.fields.items()
        }
        self.written = set()

    def execute(
        self, definition: InstructionDefinition, operands: Iterable[Operand]
    ) -> None:
        args = InstructionOperands(definition, operands, self.fields, self._read_value)
        blocks = list(args.active_blocks(definition, self.require))
        bounds = [block.write_bounds for block in blocks if block.write_bounds]
        writable = (
            set.intersection(*(args.footprint(group) for group in bounds))
            if bounds
            else None
        )
        pending = {}
        for target, expression in (
            eq for block in blocks for eq in args.active_equations(block)
        ):
            dst = args.access(target)
            value = args.equation_value(expression)
            scalar_value = args.scalar_assignment(value, dst, merge=self.merge_scalar)
            tile = (
                [[scalar_value]]
                if scalar_value is not None
                else self._tile(value, args)
            )
            if len(tile) != dst.rows or any(len(row) != dst.columns for row in tile):
                raise ValueError("result shape differs from destination")
            for start, row in zip(dst.row_starts(), tile):
                for column, value in enumerate(row):
                    address = (dst.bank, start + column)
                    if writable is not None and address not in writable:
                        raise ValueError(
                            f"write outside declared footprint at {address}"
                        )
                    if address in pending:
                        self.require(
                            pending[address] == value,
                            f"conflicting writes to {address}",
                        )
                    self._check_write(value, dst.dtype, address)
                    pending[address] = value

        for bank in {bank for block in blocks for bank in block.clobbered_banks}:
            for index in range(len(self.banks[bank])):
                address = bank, index
                if writable is not None and address not in writable:
                    raise ValueError(f"clobber outside declared footprint at {address}")
                if address not in pending:
                    pending[address] = self._clobber_value(bank)

        # Each right-hand side observes the state at instruction entry.
        for (bank, index), value in pending.items():
            self.banks[bank][index] = value
        self.written.update(pending)

    def _clobber_value(self, bank: str) -> ScalarValue:
        # One admissible concrete value. Symbolic execution covers every value.
        return 0.0 if isinstance(self.fields[bank].dtype, FloatingType) else 0

    def _read_value(self, address: Address) -> ScalarValue:
        bank, index = address
        return self.banks[bank][index]

    def require(self, condition: ConditionValue, message: str) -> None:
        if not condition:
            raise ValueError(message)

    def _check_write(
        self, value: ScalarValue, dtype: IntegerType, address: Address
    ) -> None:
        check_element(value, dtype)

    def _tile(
        self, node: Expression, operands: InstructionOperands
    ) -> list[list[ScalarValue]]:
        if isinstance(node, BankAccess):
            access = operands.access(node)
            bank = self.banks[access.bank]
            return [
                bank[start : start + access.columns] for start in access.row_starts()
            ]
        if isinstance(node, TileLiteral):
            # tile_literal validates the rectangular integer literal during capture.
            return [list(row) for row in node.rows]
        if isinstance(node, Binary) and node.op == "+":
            left = self._tile(node.left, operands)
            right = self._tile(node.right, operands)
            return [
                [a + b for a, b in zip(x, y, strict=True)]
                for x, y in zip(left, right, strict=True)
            ]
        if isinstance(node, Cast):
            return [
                [self.cast(value, node.dtype, node.overflow) for value in row]
                for row in self._tile(node.operand, operands)
            ]
        args = call_arguments(node, "dot_int", 2)
        if args is not None:
            left, right = (self._tile(arg, operands) for arg in args)
            total = sum(
                a * b
                for x, y in zip(left, right, strict=True)
                for a, b in zip(x, y, strict=True)
            )
            return [[total]]
        args = call_arguments(node, "matmul_int", 2)
        if args is not None:
            left, right = (self._tile(arg, operands) for arg in args)
            if not right or any(len(row) != len(right) for row in left):
                raise ValueError("incompatible matrix tile dimensions")
            columns = tuple(zip(*right, strict=True))
            return [
                [sum(a * b for a, b in zip(row, col)) for col in columns]
                for row in left
            ]
        for operation in ("crop_tile", "pad_tile"):
            args = call_arguments(node, operation, 3)
            if args is not None:
                tile = self._tile(args[0], operands)
                rows, cols = (
                    operands.integer(call_arguments(arg, "scalar", 1)[0])
                    for arg in args[1:]
                )
                return _resize(tile, rows, cols, operation)
        raise ValueError(f"unsupported tile expression {str(node)!r}")


def _resize(
    tile: list[list[ScalarValue]], rows: int, cols: int, operation: str
) -> list[list[ScalarValue]]:
    height, width = len(tile), len(tile[0])
    if rows <= 0 or cols <= 0:
        raise ValueError("tile dimensions must be positive")
    if operation == "crop_tile":
        if rows > height or cols > width:
            raise ValueError("cropping cannot grow a tile")
        return [row[:cols] for row in tile[:rows]]
    if rows < height or cols < width:
        raise ValueError("padding cannot shrink a tile")
    padded = [row + [0] * (cols - width) for row in tile]
    return padded + [[0] * cols for _ in range(rows - height)]
