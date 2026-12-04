"""Execute instruction equations over concrete or symbolic bank values."""

import ast
from math import prod

from .access import ELEMENT_BYTES, bind_operands, resolve_access
from .expressions import signed_i32
from .schedules.evaluation import call_arguments, parse_expression, scalar


def signed_limit(dtype):
    return 1 << (8 * ELEMENT_BYTES[dtype] - 1)


def check_element(value, dtype):
    limit = signed_limit(dtype)
    if type(value) is not int or not -limit <= value < limit:
        raise ValueError(f"{value!r} is outside {dtype}")
    return value


class Simulation:
    wrap = staticmethod(signed_i32)

    def __init__(self, fields):
        self.fields = fields
        # A concrete nonzero initial state exposes accidental reliance on cleared tiles.
        self.banks = {name: [1] * prod(field.shape or ()) for name, field in fields.items()}
        self.written = set()

    def execute(self, definition, operands):
        values, slots = bind_operands(definition, operands)
        readable = self._footprint(definition.reads, values, slots)
        writable = self._footprint(definition.writes, values, slots)
        pending = {}
        for target, expression in definition.equations:
            dst = resolve_access(self.fields, parse_expression(target), values, slots)
            tile = self._tile(parse_expression(expression), values, slots, readable)
            if len(tile) != dst.rows or any(len(row) != dst.columns for row in tile):
                raise ValueError("result shape differs from destination")
            for start, row in zip(dst.row_starts(), tile):
                for column, value in enumerate(row):
                    address = (dst.bank, start + column)
                    if address not in writable:
                        raise ValueError(f"write outside declared footprint at {address}")
                    if address in pending:
                        self.require(pending[address] == value, f"conflicting writes to {address}")
                    self._check_write(value, dst.dtype, address)
                    pending[address] = value
        if not definition.writes_within and pending.keys() != writable:
            raise ValueError("writes do not cover the declared footprint")

        # Each right-hand side observes the state at instruction entry.
        for (bank, index), value in pending.items():
            self.banks[bank][index] = value
        self.written.update(pending)

    def _footprint(self, locations, values, slots):
        return {
            address for location in locations
            for address in resolve_access(
                self.fields, parse_expression(location), values, slots
            ).addresses()
        }

    def require(self, condition, message):
        if not condition:
            raise ValueError(message)

    def _check_write(self, value, dtype, address):
        check_element(value, dtype)

    def _tile(self, node, values, slots, readable):
        if isinstance(node, ast.Subscript):
            access = resolve_access(self.fields, node, values, slots)
            if not readable.issuperset(access.addresses()):
                raise ValueError(f"read outside declared footprint in {access.bank!r}")
            bank = self.banks[access.bank]
            return [bank[start:start + access.columns] for start in access.row_starts()]
        if isinstance(node, ast.List):
            # tile_literal validates the rectangular integer literal during capture.
            return ast.literal_eval(node)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._tile(node.left, values, slots, readable)
            right = self._tile(node.right, values, slots, readable)
            return [[a + b for a, b in zip(x, y, strict=True)]
                    for x, y in zip(left, right, strict=True)]
        args = call_arguments(node, "matmul_int", 2)
        if args is not None:
            left, right = (self._tile(arg, values, slots, readable) for arg in args)
            if not right or any(len(row) != len(right) for row in left):
                raise ValueError("incompatible matrix tile dimensions")
            columns = tuple(zip(*right, strict=True))
            return [[sum(a * b for a, b in zip(row, col)) for col in columns] for row in left]
        args = call_arguments(node, "wrap_i32", 1)
        if args is not None:
            return [[self.wrap(x) for x in row]
                    for row in self._tile(args[0], values, slots, readable)]
        for operation in ("crop_tile", "pad_tile"):
            args = call_arguments(node, operation, 3)
            if args is not None:
                tile = self._tile(args[0], values, slots, readable)
                rows, cols = (scalar(call_arguments(arg, "scalar", 1)[0], values)
                              for arg in args[1:])
                return _resize(tile, rows, cols, operation)
        raise ValueError(f"unsupported tile expression {ast.unparse(node)!r}")


def _resize(tile, rows, cols, operation):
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
