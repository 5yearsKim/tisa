# TISA

TISA defines tensor accelerator instruction semantics in Python. Declare state,
instructions, contracts, schedules, and hardware resources, then simulate concrete
inputs, prove schedule correctness with Z3, and estimate hardware cycles.
The Gemmini example exports callable C kernels.

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).
Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m examples.sample.run
uv run --locked python -m examples.gemmini.run
```

The package lives in `src/tisa/`, with examples in `examples/` and tests in
`tests/`. [TISA Adapter](tisa_adapter/README.md) generates Torch and TVM
registrations from shared patterns. The [TVM/Gemmini lab](labs/tvm_gemmini/README.md)
links kernels exported by TISA in a separate environment.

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
`tisa.i8`, `tisa.i32`, `tisa.u16`, `tisa.u32`, and `tisa.u64` share the
`IntegerType` definitions in `tisa.dtype`. State fields and contract tensors accept
all five types and expose the enum member as `.dtype`. Instruction operands
use `u16`, `u32`, and `u64`.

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

Contracts, schedules, and instructions share one parser. Its `ParsedFunction` holds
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
  Use `tisa.clobbers(s.bank, ...)` for private banks an instruction may
  overwrite with unspecified values. The verifier accounts for those writes.
- Read the incoming state with `bank[index]` or `bank[start:stop]`. Assign to
  `bank.next[...]` to define an outgoing value. TISA evaluates the equations
  against the incoming state and commits them together.
- Tile expressions support addition and `tisa.matmul_int`.
  `tisa.dot_int` reduces the elementwise products of two equally shaped tiles
  to one scalar tile. In instructions and contracts, use
  `tisa.cast(value, dtype="i32", overflow="wrap")` for signed wraparound or
  `tisa.cast(value, dtype="i8", overflow="saturate")` to clamp to the destination
  range. Both modes accept any registered dtype name, including `"u16"`.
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

## Contracts and schedules

Define a portable contract with `@tisa.portable_contract("vendor.operation")`.
Declare inputs before `*` and one or more named outputs after it. Each tensor
has its own shape and integer dtype. A scalar uses `tisa.i32[()]`
and is read as `index[()]`.

Use `tisa.requires` to describe valid shapes or input values. Use
`tisa.ensure` to describe what must hold between the original inputs and the
outputs produced by one execution. A statement inside `for j in range(N)`
must hold for every `j`. Each statement can have its own loops. Loop and
sum bounds can be nonnegative integer literals or declared dimensions.

For example, this contract accepts any index that points to a maximum. For
`X = [4, 9, 9]`, a schedule may return either `1` or `2`.

```python
import tisa

N, = tisa.dims("N")

@tisa.portable_contract("example.argmax")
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

Portable contracts can use `tisa.Numeric`, `tisa.Integer`, or
`tisa.FloatingPoint` as upper dtype bounds. `Numeric` accepts every supported
integer and floating-point dtype, including `f16`, `f32`, and `f64`.
Omitting `@` leaves a tensor's state placement unconstrained. ISA contracts add
concrete state banks with their element dtype and layout requirements.

An ISA contract can call a portable contract using its own tensors. The compiler
checks input/output roles, dtype bounds, shared dimensions, and bank compatibility,
then substitutes the portable preconditions and postconditions into the caller.
Whole-tensor contract calls appear at the top level of the contract body.

```python
from tisa.contracts.library.matmul import matmul as portable_matmul

s = gemmini.locations

@gemmini.contract
def matmul(
    A: tisa.i8[M, K] @ s.dram_i8,
    B: tisa.i8[K, N] @ s.dram_i8,
    *,
    C: tisa.i32[M, N] @ s.dram_i32,
):
    portable_matmul(A, B, C=C)
```

For finite inputs, the shared matmul computes an exact dot product and converts
once to `C.dtype`.
Integer outputs truncate fractional values toward zero and wrap on overflow.
Floating-point outputs round to nearest, ties to even. This contract exposes
intermediate rounding differences in implementations that accumulate in a
limited floating-point format. Explicit integer casts can also request
`overflow="saturate"`. Floating casts accept `overflow="round"`.

The portable `conv2d` contract computes valid, stride-one, single-channel CNN
cross-correlation with a square filter. It accepts `Numeric` tensors and
requires `OH + K == H + 1` and `OW + K == W + 1`. Each exact dot product is
converted once to `Y.dtype`. Its cast specifies `integer_overflow="saturate"`,
which clips integer results and retains nearest-even rounding for floating-point
outputs. Gemmini's convolution uses the portable contract with `i8` tensors in
its DRAM state bank. [Portable convolution](src/tisa/contracts/library/conv2d.py)

Floating-point contracts support type checking and concrete simulation. The current
Z3 verifier reports floating-point state as inconclusive. Its proof machinery
continues to operate on integer state. C export uses `_Float16`, `float`, and
`double` for the corresponding floating-point tensor arguments.

The sample and Gemmini examples declare concrete ISA contracts that call the
general portable `matmul`. Compiler adapters filter candidate schedules by
the workload's concrete input and output dtypes.
Schedules for compatible composed contracts can be discovered through their
shared portable definition.

The sample and Gemmini ISAs register their schedules using
`@isa.schedule(implements=matmul)`. Put target-specific shape restrictions
in top-level `tisa.requires(...)` comparisons inside the schedule, using the
contract's dimension names. The decorators translate the Python source so loop
bounds can remain symbolic. [Portable contract](src/tisa/contracts/library/matmul.py) ·
[Gemmini contract](examples/gemmini/contract.py) ·
[Gemmini schedules](examples/gemmini/schedule.py)

Create a `tisa.ScheduleVerifier` and pass the schedule to `verify`.
For a contract with shape parameters, omitting `shape` asks for a symbolic proof
over every positive dimension assignment that meets the contract and schedule
requirements and fits the declared banks. Supplying `shape` selects the
fixed-shape executor. Contracts with fixed dimensions also use that executor.
The proof covers every legal input and initial bank state in scope.

```python
import tisa
from examples.sample.schedule import matmul_tiled

schedule_verifier = tisa.ScheduleVerifier()
schedule_verifier.verify(matmul_tiled, shape={"M": 3, "K": 3, "N": 3})
```

The symbolic verifier lowers the schedule and ISA equations to ordered writes.
It resolves reads to the last preceding write at the same address. For copies,
it compares the recovered input elements with the contract. For wrapping sums of
products, it traces contributions from the final store back to the last reset
and compares the contributing input pairs for each output. A missing or extra
pair produces a counterexample with a shape and one-hot inputs. You can replay
these inputs with `test`.

The symbolic fragment requires linear integer shape constraints and addresses,
constant loop steps, immutable inputs, and writes confined to outputs and
declared scratch. Scratch operands must come from direct input loads or zero
padding. Reductions require one reaching zero initialization, same-width
wrapping accumulation, and unique input pairs per output. Pair uniqueness makes
the comparison exact because setting just the two elements of a differing pair
to one isolates its contribution. Tiling and traversal order follow from the
lowered events.

A successful proof returns `True`. An invalid operation, empty shape domain,
or established counterexample raises `ValueError`. Unsupported schedules and
solver timeouts raise `VerificationInconclusive`. Symbolic verification uses
quantified linear integer arithmetic with a five-second timeout per query.
For a layout with a product of symbolic dimensions or strides, such as the
fully symbolic sample matmul, pass a concrete `shape` as above.

Use the same verifier to test a concrete case with supplied integer
tensors. Each test starts the other bank elements at one.

```python
schedule_verifier.test(
    matmul_tiled,
    shape={"M": 1, "K": 2, "N": 1},
    inputs={"A": [[2, 3]], "B": [[4], [5]]},
)
```

## Transforming named schedule loops

Label a loop with `for m in tisa.named(range(0, M, 2), "output_tiles"):`.
Labels must be unique within the schedule. The named loop can contain other
loops and instruction calls. Pass the label as `region=` when transforming it,
and use `index=` to target a uniquely named nested loop.

```python
from examples.gemmini.schedule import matmul_output_stationary
from tisa import ScheduleVerifier
from tisa.schedules import format_schedule

candidate = matmul_output_stationary.split(region="reduction", factor=2)
candidate = candidate.unroll(region="reduction", index="k", factor=2, name="matmul_unrolled")
print(format_schedule(candidate))
ScheduleVerifier().verify(candidate, shape={"M": 3, "K": 3, "N": 3})
```

Each transformation accepts `name=` for the new schedule. By default, TISA adds
a suffix that describes the transformation.

`split` groups consecutive iterations. `tile` accepts a mapping of loop indices
to factors from outer to inner and groups the new tile loops outside their
element loops. `unroll` expands groups up to the requested factor, including
short final groups. The C exporter already expands concrete schedules into
instruction calls, so `split` and `unroll` alone emit the same C.

Use `reorder(region="compute", order=("j", "i"))` to permute directly nested
loops. A rewrite that crosses a named region or changes which indices a loop
bound can see is rejected. `replace(region="compute", rewrite=rule)` calls a
vendor function with the selected loop and uses its returned schedule statements,
such as an `Invocation` of a hardware instruction. Verify and rank resulting
candidates with `ScheduleSelector.select` before exporting them for a requested
shape. `reorder`, `tile`, and `replace` can change instruction order or effects.

## Estimating hardware cycles

`target.select` verifies and ranks registered schedules for a contract at a concrete
shape. It picks the eligible schedule with the lowest estimated cycle count,
breaking ties by schedule name. Use `max_cycles` to reject candidates above a
cycle budget. The result includes the shape, each candidate's outcome, and
`winner`, which is `None` when the caller should fall back.

```python
from examples.gemmini.contract import matmul
from examples.gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping

gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
selection = gemmini_hw.select(matmul, shape={"M": 3, "K": 3, "N": 3})
if selection.winner is not None:
    print(selection.winner.schedule.name, selection.winner.estimate.cycles)
```

To rank an explicit set of candidates, import `ScheduleSelector` from
`tisa.schedule_selection` and call `ScheduleSelector.select(target, contract, candidates, shape=shape)`.
Use `target.build` to estimate a specific schedule independently of verification.

Declare memories, MAC arrays, and engines in a `@tisa.hardware` class. Bind
state bank names to memories and matrix instruction names to arrays with a
Python dictionary. Supply a `tisa.TimingModel` when mapping the hardware.
[Chip declaration](examples/sample/hardware.py) · [Mapping](examples/sample/run.py)

```python
from examples.sample.hardware import sample_timing
from examples.sample.run import chip, mapping, sample
from examples.sample.schedule import matmul_tiled

target = sample.map_hardware(chip, mapping=mapping, timing=sample_timing)
result = target.build(matmul_tiled, shape={"M": 3, "K": 3, "N": 3})
print(result.cycles, result.by_instruction)
```

Map opcodes to `tisa.OpTiming(engine, latency_cycles, interval_cycles)` or to a
function that returns an `OpTiming`. The function receives a read-only mapping
of operand names to concrete values. For example, an `mvin` rule can look up a
measured `OpTiming` by `(operands["rows"], operands["cols"])`. A pair of adjacent
opcodes may share one timing rule. A function for a pair receives two operand
mappings in instruction order.

The estimator expands each schedule and uses its issue order, engine start
intervals, and dependencies between resolved state accesses to calculate the
last completion cycle. It assumes unlimited queues. A candidate with a missing
opcode rule or missing operand lookup is reported as `unpriced`.
Use `ScheduleVerifier.verify` to check a schedule against its contract.
[Gemmini timing profile](examples/gemmini/hardware_mapping.py)

```bash
uv run python -m examples.sample.run --shape 3 3 3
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
compute path with zero bias. The matmul runner models overlap between engines
using [timings measured on the patched DIM=2 simulator](examples/gemmini/README.md#measure-engine-timing).
[Gemmini ISA](https://github.com/ucb-bar/gemmini#preloading) · [Hardware](examples/gemmini/hardware.py)

```bash
uv run python -m examples.gemmini.run
```

### Export a Gemmini kernel

From the repository root, export a C kernel for a fixed shape.

```bash
uv run python -m examples.gemmini.run --shape 3 3 3 --emit-c matmul.c
```

The generated file defines `void gemmini_matmul(const int8_t *A, const int8_t *B, int32_t *C)`.
Pass dense row-major buffers with disjoint storage and a naturally aligned
output. The function fences before returning. Compile with a RISC-V GNU C
compiler, the Gemmini SDK, and the parameter header for your simulator.
Place that header at `include/gemmini_params.h` under `GEMMINI_CONFIG`.
The example targets a 2×2 weight-stationary
array, signed i8 inputs, full-width i32 accumulator reads, 32-bit local
addresses, and FP32 identity scaling.

```bash
riscv64-unknown-elf-gcc -march=rv64gc -mabi=lp64d -O2 \
  -I"$GEMMINI_CONFIG" -I"$GEMMINI_SDK" -c matmul.c -o matmul.o
```

Call `schedule.export()` with a concrete shape to generate C. TISA renders the
instruction templates using the ISA's export configuration.

```python
from examples.gemmini.schedule import matmul_weight_stationary

shape = {"M": 3, "K": 3, "N": 3}
matmul_weight_stationary.export("matmul.c", shape=shape, symbol="gemmini_matmul")
```
