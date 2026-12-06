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
`tests/`. The [TVM/Gemmini adapter](integrations/tvm_gemmini/README.md)
has its own environment and links kernels exported by TISA.
An optional [StableHLO importer](src/frontends/stablehlo/import_workload.py)
extracts workload signatures and requests verified schedules for static
signed integer matmul.

```sh
uv run --locked --with jaxlib==0.5.3 python -m unittest discover -s tests -p 'stablehlo*_test.py'
```

## State layout

Declare the ISA's storage as annotated fields on a `@tisa.state` class.
Inspect a bank directly with `gemmini.state.spad.shape`. When its name is in a
variable, use `gemmini.state[bank_name].shape`.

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

The public DSL commands are defined in [commands.py](src/tisa/commands.py).
Each `@valid_in(...)` decorator declares which kinds of definitions accept the command.

```python
from tisa.commands import COMMAND_CONTEXTS, Part

assert COMMAND_CONTEXTS["place"] == {Part.SCHEDULE}
assert Part.INSTRUCTION in COMMAND_CONTEXTS["requires"]
```

Goals, schedules, and instructions share one parser. Its `ParsedFunction` holds
the Python AST and identifies TISA commands. Call `parsed.command(call)` to get
the DSL command name, or `None` for an ordinary Python call.

```python
import tisa
from tisa.parser import TisaParser

def check(i):
    tisa.requires(i < 4)

parsed = TisaParser.parse(check)
call = parsed.node.body[0].value
assert parsed.command(call) == "requires"
```

Define instructions with `@isa.instruction`. The decorator captures the definition with
symbolic operands and records its equations and branches.

Inside an instruction, use `s = tisa.get_state()` to access the owning ISA’s banks
by name, for example `s.spad[a]` and `s.acc.next[c]`.

- Annotate operands with `u16`, `u32`, or `u64`. Their declaration order is
  the simulator operand order.
- Pass symbolic comparisons to `tisa.requires(...)`. Multiple arguments form
  a conjunction. Index expressions support integer comparisons such as
  `<`, `<=`, `==`, and `!=`.
- TISA infers reads from expressions and writes from `.next` assignments.
  Use `tisa.writes_within(...)` to constrain writes to specific regions.
- Read the incoming state with `bank[index]` or `bank[start:stop]`. Assign to
  `bank.next[...]` to define an outgoing value. TISA evaluates the equations
  against the incoming state and commits them together.
- Tile expressions support addition, `tisa.matmul_int`, and `tisa.wrap_i32`.
  Simulation and schedule verification check bank names, shapes, bounds, and
  optional write bounds at each invocation.
- Use `s.reg.next[index] = tisa.scalar(value)` to write a scalar register.
  To use its value in a later instruction's predicate or address expression, use
  `tisa.read_scalar(s.reg[index])`. Addressing requires concrete register values.
- Assign `tisa.select_tile(condition, when_true, when_false)` to a next-state
  location to choose between two tile expressions. The predicate must resolve
  from the invocation's operands and configured registers. TISA infers possible reads from
  both expressions. Execution evaluates the selected expression.
- Use `s.bank.next[index] = tisa.write_if(condition, value)` for an optional
  write. A false condition skips the assignment. Like tile selection, the
  predicate must resolve from operands or configured registers.
- `tisa.grid` can address a rectangle within a tiled bank using a byte offset
  and byte stride. Use `index & mask` to extract bits from a concrete operand.

Use Python `if`, `elif`, and `else` in an instruction body to select local
values or guard state writes. For example, the one-row path below avoids
reading the stride register.

```python
if rows == 1:
    last_row = host_addr
else:
    last_row = host_addr + tisa.read_scalar(s.load_stride[channel])
end = last_row + cols
```

A branch can also contain `tisa.requires(...)` or `.next` assignments. Only
the selected branch's requirements and writes apply. A local used after the
branch needs a value on every path. The expression form
`a if condition else b` works too.

Instruction capture translates Python operators such as `i + 1` and `i == j`
into expression nodes using the source of the instruction and its symbolic helpers.
For generated definitions without source, construct nodes such as
`Binary(i, "+", Constant(1))` and `Comparison(i, "<", Constant(4))` from
`tisa.nodes` directly. Write branch
bodies using local values and TISA state operations. Python helpers execute
during capture, as do loops over concrete ranges. Both symbolic arms are
captured, so keep Python side effects outside them. A symbolic branch must
rejoin before a `return`, `break`, or `continue` leaves it. A scalar assignment such as
`s.reg.next[0] = tisa.scalar(0 if a > b else 1)` can be proved with symbolic
data values. Branches that select writes or addresses still require a
condition that resolves from operands or configured registers.

## Goals and schedules

Define a portable goal with `@tisa.portable_goal("vendor.operation")`.
Declare inputs before `*` and one or more named outputs after it. Each tensor
has its own shape and signed element type. A scalar uses `tisa.i32[()]`
and is read as `index[()]`.

Use `tisa.requires` to describe valid shapes or input values. Use
`tisa.ensure` to describe what must hold between the original inputs and the
outputs produced by one execution. A statement inside `for j in range(N)`
must hold for every `j`. Each statement can have its own loops. Loop and
sum bounds can be nonnegative integer literals or declared dimensions.

For example, this goal accepts any index that points to a maximum. For
`X = [4, 9, 9]`, a schedule may return either `1` or `2`.

```python
import tisa

N, = tisa.dims("N")

@tisa.portable_goal("example.argmax")
def argmax(X: tisa.i32[N], *, index: tisa.i32[()]):
    i = index[()]
    tisa.ensure(0 <= i < N)
    for j in range(N):
        tisa.ensure(X[i] >= X[j])
```

A schedule must write every element of every declared output. The author
chooses how tightly the postconditions constrain those values. For example,
a postcondition about only the diagonal leaves the other values unrestricted.
Data-dependent tensor accesses are bounds-checked in simulation and proof.
Declare index bounds before any input precondition that relies on them.

The sample ISA and Gemmini implement the shared matmul goal using
`@isa.schedule(implements=matmul)`. Put target-specific shape restrictions
in top-level `tisa.requires(...)` comparisons inside the schedule, using the
goal's dimension names. The decorators translate the Python source so loop
bounds can remain symbolic. [Shared goal](src/tisa/goals/library/matmul.py) ·
[Gemmini schedules](examples/gemmini/schedule.py)

Create a `tisa.ScheduleVerifier` and pass the schedule and its concrete shape
to each call. `verify` uses Z3 to prove that the schedule meets its goal for
every valid input and initial bank state at that shape. It returns `True` on
proof, raises `ValueError` for invalid operations or a counterexample, and
raises `RuntimeError` if Z3 is inconclusive. Each solver query has a
five-second timeout.

```python
import tisa
from examples.sample.schedule import matmul_tiled

schedule_verifier = tisa.ScheduleVerifier()
schedule_verifier.verify(matmul_tiled, shape={"M": 3, "K": 3, "N": 3})
```

Use the same verifier to test a concrete case with supplied signed integer
tensors. Each test starts the other bank elements at one.

```python
schedule_verifier.test(
    matmul_tiled,
    shape={"M": 1, "K": 2, "N": 1},
    inputs={"A": [[2, 3]], "B": [[4], [5]]},
)
```

## Estimating hardware cycles

`target.select` verifies and ranks registered schedules for a goal at a concrete
shape. It picks the eligible schedule with the lowest estimated cycle count,
breaking ties by schedule name. Use `max_cycles` to reject candidates above a
cycle budget. The result includes the shape, each candidate's outcome, and
`winner`, which is `None` when the caller should fall back.

```python
from examples.gemmini.run import chip, gemmini, mapping
from tisa.goals.library.matmul import matmul_i8_i32

target = gemmini.map_hardware(chip, mapping=mapping)
selection = target.select(matmul_i8_i32, shape={"M": 3, "K": 3, "N": 3})
if selection.winner is not None:
    print(selection.winner.schedule.name, selection.winner.estimate.cycles)
```

To rank an explicit set of candidates, import `GoalAchiever` from
`tisa.goal_achiever` and call `GoalAchiever.achieve(target, goal, candidates, shape=shape)`.
Use `target.build` to estimate a specific schedule independently of verification.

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
operand delivery and accumulator updates. Use `ScheduleVerifier.verify` for goal verification.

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
bank, and `mvout` takes an explicit byte stride.

In this weight-stationary model, `matmul_preload(src_addr, src_rows, src_cols,
dst_addr, dst_rows, dst_cols)` stages a rectangle of B from scratchpad and
specifies the rectangle of C to write. Both local addresses count rows.
Bit 31 of a C address selects the accumulator, and bit 30 enables addition to
its previous value. The all-ones address (`GARBAGE`) supplies zero weights as
a source or discards C as a destination.

For example, `matmul_preload(2, 2, 1, ACC, 1, 1)` stages a 2×1 weight tile
starting at scratchpad row 2 and selects a 1×1 result at accumulator row 0.
The following `matmul_compute_preloaded(a, depth)` uses the staged weights
and retains them for reuse. A subsequent preload can specify a new output and
a `GARBAGE` source, followed by `matmul_compute_accumulated(a, depth)` to use
the retained weights. The exporter emits each preload in schedule order and
packs its six fields into Gemmini's two 64-bit operands. The example supports
positive tile extents, full-width accumulator outputs, and the weight-stationary
compute path with zero bias. Its cycle estimates model serial execution.
[Gemmini ISA](https://github.com/ucb-bar/gemmini#preloading) · [Hardware](examples/gemmini/hardware.py)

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
local tile slot to two rows, and packs each explicit preload into its two hardware operands.

```python
from examples.gemmini.export import write_gemmini_asm, write_gemmini_c
from examples.gemmini.lowering import lower_gemmini
from examples.gemmini.schedule import matmul_weight_stationary

commands = lower_gemmini(matmul_weight_stationary, shape={"M": 3, "K": 3, "N": 3})
write_gemmini_c(commands, "matmul.c")
write_gemmini_asm(commands, "matmul.S")
```
