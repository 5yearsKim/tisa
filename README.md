# TISA

TISA defines tensor accelerator instruction semantics in Python. Declare state,
instructions, goals, schedules, and hardware resources, then simulate concrete
inputs, prove schedule correctness with Z3, and estimate hardware cycles.
The Gemmini example exports callable C and RV64 assembly kernels.

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).
Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m examples.sample.run
uv run --locked python -m examples.gemmini.run
```

The package lives in `src/tisa/`, with examples in `examples/` and tests in
`tests/`. The [standalone TVM/Gemmini sample](integrations/tvm_gemmini/README.md)
has its own environment. An optional [StableHLO importer](src/frontends/stablehlo/import_workload.py)
extracts workload signatures.

```sh
uv run --no-project --with jaxlib==0.5.3 python tests/stablehlo_test.py
```

## State layout

Declare the ISA's storage as annotated fields on a `@tisa.state` class.

```python
import tisa

@tisa.state
class SampleState:
    buf: tisa.i8[6]
    acc: tisa.i32[2, 2, 2]


sample = tisa.ISA("sample", state=SampleState)
```

All dimensions are positive, concrete integers. The ISA uses this layout for
field lookup in instructions, simulation, and schedule verification.

| Annotation | Layout |
| --- | --- |
| `tisa.i32` | Scalar register |
| `tisa.i8[N]` | Flat buffer of `N` elements |
| `tisa.i8[R, C]` | One `R × C` tile, selected with `bank[0]` |
| `tisa.i8[N, R, C]` | `N` tiles of shape `R × C`, selected with `bank[i]` |

The simulator takes initial values at execution time. Pass the decorated state
class to `tisa.ISA`.

The sample combines [its state layout](examples/sample/state.py) with
[slice copy and tile multiply-accumulate](examples/sample/instructions.py).

```bash
uv run python -m unittest discover -s tests -v
```

## Instruction definitions

Define instructions with `@isa.instruction`. The decorator runs the definition
once with symbolic operands and records its equations.

Inside an instruction, use `s = tisa.get_state()` to access the owning ISA’s banks
by name, for example `s.spad[a]` and `s.acc.next[c]`.

- Annotate operands with `u16`, `u32`, or `u64`. Their declaration order is
  the simulator operand order.
- Pass symbolic comparisons to `tisa.requires(...)`. Multiple arguments form
  a conjunction. Index expressions support addition and comparisons
  `<`, `<=`, and `==`.
- Declare exact footprints with `tisa.reads(...)` and `tisa.writes(...)`.
  Use an empty argument list for an instruction with no reads or writes.
- Read the incoming state with `bank[index]` or `bank[start:stop]`. Assign to
  `bank.next[...]` to define an outgoing value. TISA evaluates the equations
  against the incoming state and commits them together.
- Tile expressions support addition, `tisa.matmul_int`, and `tisa.wrap_i32`.
  Simulation and schedule verification check bank names, shapes, bounds, and
  declared effects at each invocation.
- Use `s.reg.next[index] = tisa.scalar(value)` to write a scalar register.
  Declare it in `tisa.writes`. To use its value in a later instruction's
  predicate or address expression, declare the read and use
  `tisa.read_scalar(s.reg[index])`. Addressing requires concrete register values.
- Assign `tisa.select_tile(condition, when_true, when_false)` to a next-state
  location to choose between two tile expressions. The predicate must resolve
  from the invocation's operands and configured registers. Declare reads for
  both expressions. Execution evaluates the selected expression.

Python helpers and loops over concrete ranges run during definition. Symbolic
loops, conditional effects, and instruction encodings are outside this first
version.

## Goals and schedules

The matmul goal uses positional tensor inputs and one keyword-only tensor
output. Use `tisa.dims` to declare symbolic dimensions and `tisa.ensure` to
state the output equation. Attach an ordered schedule with
`@sample.schedule(implements=matmul)`. The decorators translate the Python
source so loop bounds can remain symbolic. [Goal](examples/sample/goal.py) ·
[Schedule](examples/sample/schedule.py)

Use `tisa.check_schedule` to prove that a schedule meets its goal for every
valid input and initial bank state at the supplied shape. The checker uses
`z3-solver` directly, returns `True` on proof, raises `ValueError` for invalid
operations or a counterexample, and raises `RuntimeError` if Z3 is inconclusive.
Each solver query has a five-second timeout. `tisa.check` also runs this proof.

```python
import tisa
from examples.sample.schedule import matmul_tiled

tisa.check_schedule(matmul_tiled, shape={"M": 3, "K": 3, "N": 3})
```

Use `tisa.test_schedule` to run one concrete case with supplied signed integer
matrices. Other bank elements start at one.

```python
tisa.test_schedule(
    matmul_tiled,
    shape={"M": 1, "K": 2, "N": 1},
    inputs={"A": [[2, 3]], "B": [[4], [5]]},
)
```

## Estimating hardware cycles

Declare memories and MAC arrays in a `@tisa.hardware` class. Bind state bank
names to memories and matrix instruction names to arrays with a Python
dictionary. [Chip declaration](examples/sample/hardware.py) · [Mapping](examples/sample/run.py)

```python
target = sample.map_hardware(chip, mapping=mapping)
result = target.build(matmul_tiled, shape={"M": 3, "K": 3, "N": 3})
print(result.cycles, result.by_instruction)
```

The Python estimator expands the schedule for the given shape and derives
memory traffic and MAC counts from instruction equations. It sums instruction
cycles serially, merges contiguous rows into one memory transaction, and charges
separate transactions for strided rows. The array's MAC rate includes local
operand delivery and accumulator updates. Use `tisa.check` for goal verification.

```bash
uv run python -m examples.sample.run
```

## Gemmini example

The Python Gemmini example models weight-stationary matmul on a 2×2 mesh.
The schedule preloads each B tile once per output-column and reduction tile,
then reuses it across output row tiles. It supports matrix dimensions from 1
through 4, including partial tiles. [Instructions](examples/gemmini/instructions.py) ·
[Schedule](examples/gemmini/schedule.py)

The commands use explicit scratchpad and accumulator tile slots and byte
offsets into flat host banks. `config_mvin` sets the byte strides for the A and
B load channels. `mvin` reads its channel's stride from the control register
bank, and `mvout` takes an explicit byte stride. Preload saves the selected B
slot and an accumulate bit in control registers. For the first output row
tile, `matmul_compute_preloaded` reads B from the selected scratchpad slot
and retains that tile in the array. For subsequent row tiles,
`matmul_compute_accumulated` reuses the retained weights.
The schedule calls `gemmini.matmul_preload(b, 0)` for the first reduction tile
and `gemmini.matmul_preload(b, 1)` for subsequent tiles. Both compute commands
use the saved bit. Zero overwrites the destination, and one adds its old value
to the product. The example models this subset at the
Python DSL level. Its timing is a serial estimate with an ideal DRAM responder,
a modeled weight preload transfer, and the Python estimator's transaction
rules. [Hardware](examples/gemmini/hardware.py)

```bash
uv run python -m examples.gemmini.run
```

### Export a Gemmini kernel

From the repository root, export either format or request both for the same fixed shape.

```bash
uv run python -m examples.gemmini.run --shape 3 3 3 --emit-c matmul.c --emit-asm matmul.S
```

Both files define `void gemmini_matmul(const int8_t *A, const int8_t *B, int32_t *C)`.
Link one implementation per executable. Pass dense row-major buffers with disjoint
storage and a naturally aligned output. The function fences before returning.
The C source uses the Gemmini SDK. Compile with a RISC-V GNU C compiler and
the `gemmini-rocc-tests` root on the include path. The assembly uses RV64
custom-3 instructions directly. The example targets a 2×2 weight-stationary
array, signed i8 inputs, full-width i32 accumulator reads, 32-bit local
addresses, and FP32 identity scaling.

```bash
riscv64-unknown-elf-gcc -march=rv64gc -mabi=lp64d -O2 -I"$GEMMINI_SDK" -c matmul.c -o matmul-c.o
riscv64-unknown-elf-gcc -march=rv64gc -mabi=lp64d -c matmul.S -o matmul-asm.o
```

The Python API exposes the shared command list so both writers can reuse it.
The lowering binds host offsets to the caller's A, B and C pointers, maps each
local tile slot to two rows, and pairs each compute with its output preload.

```python
from examples.gemmini.export import write_gemmini_asm, write_gemmini_c
from examples.gemmini.lowering import lower_gemmini
from examples.gemmini.schedule import matmul_weight_stationary

commands = lower_gemmini(matmul_weight_stationary, shape={"M": 3, "K": 3, "N": 3})
write_gemmini_c(commands, "matmul.c")
write_gemmini_asm(commands, "matmul.S")
```
