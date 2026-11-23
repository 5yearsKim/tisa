"""Bind a workload to ISA storage and emit a temporary reference transition."""

from dataclasses import dataclass
from pathlib import Path
import re
import runpy
import subprocess


IMPORTER = (
    Path(__file__).resolve().parents[1] / "src/frontends/stablehlo/import_workload.py"
)
TILE = re.compile(r"([a-zA-Z_][a-zA-Z_0-9]*)\[([0-9]+)\]")
SLICE = re.compile(r"([a-zA-Z_][a-zA-Z_0-9]*)\[([0-9]+):([0-9]+)\]")
REFERENCE = "workload_goal"


@dataclass(frozen=True)
class Bank:
    dtype: str
    slots: int
    register: bool
    rows: int
    cols: int

    @property
    def element_count(self):
        return self.slots * (self.rows * self.cols if self.rows else 1)

    def declaration(self, name):
        if self.rows:
            return f"{name}: Tile<{self.dtype}, {self.rows}, {self.cols}>[{self.slots}]"
        return f"{name}: {self.dtype}" + ("" if self.register else f"[{self.slots}]")


def read_layout(binary, isa):
    result = subprocess.run(
        [binary, "--state", isa], check=False, capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    banks = {}
    for line in result.stdout.splitlines():
        name, dtype, slots, register, rows, cols = line.split()
        banks[name] = Bank(dtype, int(slots), register == "1", int(rows), int(cols))
    return banks


def read_mlir(path):
    try:
        frontend = runpy.run_path(str(IMPORTER))
    except ModuleNotFoundError as error:
        if error.name != "jaxlib":
            raise
        raise ValueError("StableHLO goals require jaxlib; run with uv and jaxlib==0.5.3") from error
    try:
        return frontend["import_workload"](Path(path).read_text(encoding="utf-8"))
    except frontend["ir"].MLIRError as error:
        raise ValueError(f"{path}: {error}") from error


def bind_tile(banks, binding):
    match = TILE.fullmatch(binding)
    if not match:
        raise ValueError(f"expected BANK[TILE], got {binding!r}")
    name, index = match.groups()
    bank = banks[name]
    if not bank.rows or int(index) >= bank.slots:
        raise ValueError(f"invalid tile binding {binding!r}")
    return bank, f"${name}[{int(index)}]"


def bind_tiles(banks, binding, shape, dtype):
    locations = [binding] if isinstance(binding, str) else binding
    if not locations:
        raise ValueError("expected a nonempty tile binding")
    first, _ = bind_tile(banks, locations[0])
    rows, cols = shape
    if rows % first.rows or cols % first.cols:
        raise ValueError(f"shape {shape} is not divisible into tiles of {first.rows}x{first.cols}")
    grid_rows, grid_cols = rows // first.rows, cols // first.cols
    if len(locations) != grid_rows * grid_cols:
        raise ValueError(f"shape {shape} requires {grid_rows * grid_cols} tiles")
    tiles = []
    for location in locations:
        bank, tile = bind_tile(banks, location)
        if (bank.dtype, bank.rows, bank.cols) != (dtype, first.rows, first.cols):
            raise ValueError(f"incompatible tile type at {location!r}")
        tiles.append(tile)
    return [tiles[i:i + grid_cols] for i in range(0, len(tiles), grid_cols)], (
        first.rows, first.cols
    )


def transpose(tiles, tile_shape):
    if tile_shape[0] != tile_shape[1]:
        raise ValueError("transposed bindings require square tiles")
    return [[f"transpose_if({tile}, scalar(1))" for tile in row] for row in zip(*tiles)]


def matmul_effects(workload, goal, banks, reads, updates):
    inputs = goal["input_tiles"]
    if len(inputs) != (3 if workload.accumulate else 2):
        raise ValueError("input_tiles must bind every function argument")
    lhs, lhs_tile = bind_tiles(banks, inputs[0], workload.lhs_shape, "i8")
    rhs, rhs_tile = bind_tiles(banks, inputs[1], workload.rhs_shape, "i8")
    output, output_tile = bind_tiles(
        banks, goal["output_tile"], workload.output_shape, "i32"
    )
    reads.extend(tile for grid in (lhs, rhs) for row in grid for tile in row)
    if workload.lhs_axis == 0:
        lhs = transpose(lhs, lhs_tile)
    if workload.rhs_axis == 1:
        rhs = transpose(rhs, rhs_tile)
    lhs_rows, lhs_cols = lhs_tile if workload.lhs_axis == 1 else lhs_tile[::-1]
    rhs_rows, rhs_cols = rhs_tile if workload.rhs_axis == 0 else rhs_tile[::-1]
    if lhs_cols != rhs_rows or (lhs_rows, rhs_cols) != output_tile:
        raise ValueError("matmul tile shapes do not match")
    if workload.accumulate:
        initial, initial_tile = bind_tiles(banks, inputs[2], workload.output_shape, "i32")
        if initial_tile != output_tile:
            raise ValueError("initial accumulator and output tile shapes do not match")
        reads.extend(tile for row in initial for tile in row)
    for i, row in enumerate(output):
        for j, destination in enumerate(row):
            terms = [f"matmul_int({tile}, {rhs[k][j]})" for k, tile in enumerate(lhs[i])]
            if workload.accumulate:
                terms.insert(0, initial[i][j])
            updates.append((destination, f"wrap_i32({' + '.join(terms)})"))


def bind_slice(banks, binding, size, dtype):
    match = SLICE.fullmatch(binding)
    if not match:
        raise ValueError(f"expected BANK[START:END], got {binding!r}")
    name, start, end = match.groups()
    bank = banks[name]
    start, end = int(start), int(end)
    if bank.rows or bank.register or bank.dtype != dtype or end - start != size or end > bank.slots:
        raise ValueError(f"expected a {dtype} slice of length {size}, got {binding!r}")
    return name, start, end


def convolution_effects(workload, goal, banks, reads, updates):
    image_rows, image_cols = workload.image_shape
    filter_rows, filter_cols = workload.filter_shape
    output_rows, output_cols = workload.output_shape
    if filter_rows * filter_cols * 128 * 128 > 2**31 - 1:
        raise ValueError("convolution reduction may overflow i32")
    image_binding, filter_binding = goal["input_slices"]
    image, image_start, image_end = bind_slice(
        banks, image_binding, image_rows * image_cols, "i8"
    )
    kernel, filter_start, filter_end = bind_slice(
        banks, filter_binding, filter_rows * filter_cols, "i8"
    )
    output, output_start, _ = bind_slice(
        banks, goal["output_slice"], output_rows * output_cols, "i32"
    )
    reads.extend([f"${image}[{image_start}:{image_end}]", f"${kernel}[{filter_start}:{filter_end}]"])
    for row in range(output_rows):
        for col in range(output_cols):
            terms = []
            for i in range(filter_rows):
                for j in range(filter_cols):
                    image_index = image_start + (row + i) * image_cols + col + j
                    filter_index = filter_start + i * filter_cols + j
                    terms.append(f"${image}[{image_index}] * ${kernel}[{filter_index}]")
            slot = output_start + row * output_cols + col
            updates.append((f"${output}[{slot}:{slot + 1}]", f"scalar({' + '.join(terms)})"))


def check_scalar(banks, name, value):
    bank = banks[name]
    lo, hi = (-128, 127) if bank.dtype == "i8" else (-2**31, 2**31 - 1)
    if not bank.register or type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} requires a signed {bank.dtype} scalar register value")
    return value


def build_reference(workload, banks):
    goal = workload["goal"]
    reads, updates = [], []
    allowed = {"assumptions", "registers", "tile_copies"}
    if "source" in goal:
        computation = read_mlir(goal["source"])
        if hasattr(computation, "image_shape"):
            allowed.update({"source", "input_slices", "output_slice"})
            convolution_effects(computation, goal, banks, reads, updates)
        else:
            allowed.update({"source", "input_tiles", "output_tile"})
            matmul_effects(computation, goal, banks, reads, updates)

    if goal.keys() - allowed:
        raise ValueError(f"unknown goal fields: {', '.join(sorted(goal.keys() - allowed))}")
    assumptions = goal.get("assumptions", {})
    for name, value in assumptions.items():
        check_scalar(banks, name, value)
    for name, value in goal.get("registers", {}).items():
        if isinstance(value, dict):
            index = value["operand"]
            if value.keys() != {"operand"} or type(index) is not int or not 0 <= index < len(workload["operands"]):
                raise ValueError(f"invalid goal operand reference for {name}")
            value = workload["operands"][index]
        value = check_scalar(banks, name, value)
        # TISA index literals are unsigned, so express a negative literal as subtraction.
        literal = str(value) if value >= 0 else f"0 - {-value}"
        updates.append((f"${name}", f"scalar({literal})"))

    for destination, copy in goal.get("tile_copies", {}).items():
        if copy.keys() - {"from", "transpose"} or type(copy.get("transpose", False)) is not bool:
            raise ValueError(f"invalid tile copy for {destination}")
        source_bank, source = bind_tile(banks, copy["from"])
        target_bank, target = bind_tile(banks, destination)
        if (source_bank.dtype, source_bank.rows, source_bank.cols) != (
            target_bank.dtype, target_bank.rows, target_bank.cols
        ):
            raise ValueError(f"incompatible tile copy to {destination}")
        reads.append(source)
        expression = source
        if copy.get("transpose"):
            expression = transpose([[source]], (source_bank.rows, source_bank.cols))[0][0]
        updates.append((target, expression))

    reads = list(dict.fromkeys(reads))
    targets = [target for target, _ in updates]
    if len(targets) != len(set(targets)):
        raise ValueError("a goal cannot write the same location twice")
    if not updates:
        raise ValueError("expected a workload computation or a state update")
    state = "\n".join(f"  {bank.declaration(name)}" for name, bank in banks.items())
    read_list = ", ".join(reads) if reads else "none"
    write_list = ", ".join(targets)
    statements = []
    for target, expression in updates:
        name, bracket, selection = target.partition("[")
        statements.append(f"  ensures {name}'{bracket}{selection} = {expression}")
    effects = "\n".join(statements)
    return f"""state {{
{state}
}}
instruction {REFERENCE}() {{
  requires 0 == 0
  reads {read_list}
  writes {write_list}
{effects}
}}
"""
