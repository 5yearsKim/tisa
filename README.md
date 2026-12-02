# tisa

tisa specifies tensor accelerator instruction semantics. The
[sample instruction file](examples/sample/instructions.tisa) defines the toy
instructions and imports the shared bank layout from
[its state file](examples/sample/state.tisa). The
[Gemmini example](examples/gemmini/README.md) models a weight-stationary command
sequence and its data movement. The caller supplies the initial bank values.

An entry file declares state or uses `import state from "state.tisa"`.
It can then load instruction families with
`import instructions from "matmul.tisa"` before its own definitions.
Instruction family files contain definitions and can import other families.
All paths are relative to the file containing the import. Imports load in
declaration order before local definitions. Each file loads once, and
cyclic imports are errors. All instructions share the entry file's state.

Inside an instruction, prefix shared state references with `$`. For example,
`$acc[c]` reads the original tile and `$acc'[c]` names its value after execution.
Operands and `let` bindings use bare names, such as `c`. State declarations and
CLI bank arguments also use bare names.

Use `for i in lo : hi limit N` to generate equations over a half-open range.
`sum i in lo : hi limit N` adds a fixed-shape tile expression elementwise over
that range. An empty sum gives a zero tile. `max` uses the same syntax for
elementwise maxima and requires a nonempty range. The validator checks the
limits and regular write targets, and the evaluator commits the equations
together. `clamp_int(tile, scalar(lo), scalar(hi))` limits each tile element
to the inclusive interval.
Use `if condition { tile } else { tile }` to select between two tiles of the
same fixed shape. Conditions joined by `&&` are checked left to right. The
evaluator reads only the selected branch, and the validator checks each branch's
accesses under its guard.
Declare a maximum footprint with `writes within` when an instruction updates
only part of it. A `grid(offset, rows, cols, stride)` selection uses byte
offsets and strides into a bank and checks bounds and write overlap at runtime.
Index products evaluate exactly. Static checks may conservatively reject
nonlinear index expressions whose bounds cannot be proven.

Build and test with Bazelisk or Bazel 9.3.3.
The first build generates the parser and compiles Z3 for static validation.

```sh
bazel test //...
```

See the [style guide](docs/STYLE.md) for C++ naming conventions.

Run the overlapping slice copy example from the repository root.

```sh
host_zeros=$(python3 -c 'print(",".join(["0"] * 64))')
bazel run //:tisa -- examples/sample/instructions.tisa slice_copy 1 0 4 -- \
  spad=1,2,-3,4,5,-6,7,8 acc=0,0,0,0,0,0,0,0 buf=10,20,30,40,50,60 \
  host_i8="$host_zeros" host_i32="$host_zeros"
```

The result includes `buf=10,10,20,30,40,60` and the original `spad` and
`acc` values. Operands follow the declaration order.
Supply each state bank once as `BANK=v1,v2,...`. Flatten tile banks by tile,
then by row within each tile.

The sample ISA's `load(dst, offset, stride, rows, cols)` reads a rectangle
from `host_i8` into a 2×2 scratchpad tile and zero-fills the unused lanes.
`store(src, offset, stride, rows, cols)` writes the upper-left rectangle of
an accumulator tile to `host_i32`. Both instructions take offsets and row
strides in **elements** of their host bank. Each bank holds 64 elements.
The transfers run in the ISA simulator.

## Check a goal and schedule

Verify the [dot2 example](examples/sample/dot2.tisa) from the repository root.

```sh
bazel run //:tisa-check -- examples/sample/dot2.tisa
```

The checker resolves the ISA import relative to the schedule file. It
symbolically executes the written instructions, checks that they are legal
for every initial state, and compares the output and preserved storage.
Removing `>> zero(0)` produces a counterexample with an old accumulator
value. The checker reports an inconclusive result if it cannot finish a proof.

Each file checked this way contains one goal and one schedule. The goal uses
half-open sum ranges and exact integer arithmetic.
`i32` and `wrap_i32` convert to signed 32-bit values with wraparound.

### Verify a tiled schedule

Pass concrete dimensions to check the [tiled matmul schedule](examples/sample/matmul.tisa).

```sh
bazel run //:tisa-check -- examples/sample/matmul.tisa --shape M=3,K=5,N=7
```

The checker expands the half-open loops using these dimensions and checks
the resulting instructions for all input values at this shape. It packs
the dense row-major views declared with `in` consecutively in each bank,
starting at element zero. In this example, `base(A)` is 0 and `base(B)` is
15 in `$host_i8`. `base(C)` is 0 in `$host_i32`. The views must fit in their
banks. A binding such as `input A at $spad[0]` fixes the location to that tile.

`let a = $spad[0]` gives the existing tile a local name, and
`>> mma(c, a, b)` emits one instruction from the selected ISA.
`clobber a, b, c` allows the schedule to leave those three tiles changed.
The checker verifies the output and requires all other storage to be
preserved. Exact verification is the default, and the optional
`@exact` decorator makes it explicit.

### Proposed schedule composition

The [GEMM example](examples/sample/gemm.tisa) shows two ways to invoke matmul.

- `apply matmul_tiled(A, B) into D` selects the schedule and passes the
  caller's view of `D` as its output. GEMM still needs the original `C` for
  the scale-and-add loop, so this schedule requires `disjoint(C, D)`.
- `let P = optimize matmul(A, B) by cycles` asks for the applicable verified
  schedule with the lowest estimated cycle count. Its result gets a temporary
  view in the callee's output bank, separate from live storage and reserved
  through the last use of `P`. The call requires enough free space for this
  view. With `by host_bytes`, the cost would be bytes transferred between
  host memory and the accelerator. This example imports one candidate.

Both call forms check the target, shapes, bindings, and preconditions.
The checker would infer writes from the emitted ISA instructions and nested
calls. For example, `matmul_tiled` overwrites `$spad[0]`, `$spad[1]`, and
`$acc[0]`. A call is invalid if any write destroys a value the caller still
needs. On return, the callee's writes must be visible to the next statement,
including a block running on another target.

For in-place GEMM, `same_view(C, D)` means both names cover exactly the same
elements in the same order. The temporary-product schedule reads each original
`C[i,j]` before writing `D[i,j]`, so it supports this case. The direct-output
schedule would destroy the original `C` during matmul. Both schedules exclude
partially overlapping views.

In both schedules, `target cpu = backend("riscv64")` binds the name `cpu`
to the RISC-V backend. The `on cpu { ... }` block selects that target for
the GEMM scale-and-add loops. In the proposed language, an undeclared
target or an unavailable backend is a compile-time error.

The C++ API exposes `load_program` for files and `parse` for self-contained
source in [parser.h](src/parser/parser.h). See [semantics.h](src/isa/semantics.h)
for `validate` and `execute`. Validation checks expression shapes,
access bounds, and declared regions under the instruction's preconditions.
Execution checks that results fit their destination element types before
committing all writes together.

Use `writes none` with no `ensures` clauses for an instruction that leaves
the modeled state unchanged.

## StableHLO input examples

The [StableHLO importer](src/frontends/stablehlo/import_workload.py) reads
verified computations and extracts tensor shapes and contraction axes. Run the
parser tests with the optional MLIR dependency.

```sh
uv run --no-project --with jaxlib==0.5.3 python tests/stablehlo_test.py
```

The [Gemmini emitter](src/targets/gemmini/gemmini.h) accepts an explicit
command sequence and encodes it as RV64 assembly. The Core tests exercise
emission and replay for handwritten command sequences.
