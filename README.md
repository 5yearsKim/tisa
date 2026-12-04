# tisa

tisa specifies tensor accelerator instruction semantics. The
[sample instruction file](examples/sample/instructions.tisa) defines the toy
instructions and imports the shared bank layout from
[its state file](examples/sample/state.tisa). The
[Gemmini example](examples/gemmini/README.md) models a weight-stationary command
sequence and its data movement. The caller supplies the initial bank values.

The [Python DSL](python/README.md) uses uv and emits TISA modules for the
existing validator, simulator, and schedule checker.

The [TVM Relax BYOC integration](integrations/tvm/README.md) offloads supported
matmuls to TISA-generated Gemmini kernels.

Import the state layout at file scope and attach it to a named ISA with
`with state`. For example, a Gemmini ISA using just the matmul family reads

```tisa
import state from "state.tisa"

isa gemmini with state {
  import instructions from "matmul.tisa"
}
```

`with state` requires exactly one top-level state import. A named ISA import
must match the declared ISA name. The ISA body can import instruction families
and define local instructions after those imports.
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

The dot2 module imports the ISA directly so the checker can verify it independently of any hardware profile. It
symbolically executes the written instructions, checks that they are legal
for every initial state, and compares the output and preserved storage.
Removing `>> zero(0)` produces a counterexample with an old accumulator
value. The checker reports an inconclusive result if it cannot finish a proof.

Single-schedule checking accepts an inline goal or an imported goal. The goal uses
half-open sum ranges and exact integer arithmetic.
`i32` and `wrap_i32` convert to signed 32-bit values with wraparound.

The [row-wise Q7 softmax goal](examples/goals/softmax_q7.tisa) specifies
accuracy with `ensure weights within 1 of 127 * softmax(logits / D)`.
For each row, the checker proves that each output is in `0..127` and at most
one count from its ideal scaled probability. `D` is the number of integer
logit units per real unit. Run `bazel test //:softmax_contract_test` for
examples of accepted schedules and a rejected schedule with a counterexample.

### Verify a tiled schedule

The [tiled matmul example](examples/sample/matmul.tisa) imports its hardware once.
The goal names the target and the schedule inherits its ISA.

```tisa
import hardware sample_v1 from "hardware.tisa"

goal matmul<M, K, N>(A: i8[M,K], B: i8[K,N]) -> C: i32[M,N]
  on sample_v1
{
  C[i,j] = wrap_i32(sum k in 0..K { i32(A[i,k]) * i32(B[k,j]) })
}

schedule matmul_tiled implements matmul { ... }
```

In the hardware file, `hardware sample_v1 implements sample` binds the profile
to its `import isa sample from "instructions.tisa"`. Each path resolves relative
to the file containing that import. A schedule in another module inherits the
same ISA through `import goal matmul from "..."`.

A goal without a hardware target can still use a schedule module's single ISA
import. With multiple ISA imports, use `schedule ... implements matmul uses sample`
to choose one explicitly. The checker also accepts the earlier `on sample`
schedule spelling and `hardware ... models sample` declarations.

Pass concrete dimensions to verify and cost the schedule.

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
`may_overwrite a, b, c` allows the schedule to leave those three tiles changed.
The checker verifies the output and requires all other storage to be
preserved. Exact verification is the default, and the optional
`@exact` decorator makes it explicit.

### Declare input requirements and schedule constraints

Place optional clauses between the goal's return type and its equation block.
For example, the [single-tile matmul goal](examples/sample/matmul_bounded.tisa)
restricts each dimension to the range 1 through 2 and sets a 300-cycle budget.

```tisa
goal matmul_bounded<M, K, N>(A: i8[M,K], B: i8[K,N]) -> C: i32[M,N]
  on sample_v1
  requires M > 0 && M <= 2
  requires K > 0 && K <= 2
  requires N > 0 && N <= 2
  constraint cycles <= 300
  minimize cycles
{
  C[i,j] = wrap_i32(sum k in 0..K { i32(A[i,k]) * i32(B[k,j]) })
}
```

`requires` checks concrete shape parameters before schedule expansion. Each
condition can compare integer expressions using `<`, `<=`, `==`, `!=`, `>=`
or `>`. Use `&&` or multiple clauses to require every condition.
`constraint` compares a schedule metric against an integer expression
that may depend on the shape. Every constraint must hold. Currently the
available metric is `cycles`, evaluated using the goal's hardware target or the CLI override.
`minimize cycles` declares the objective. With a hardware profile, checking
one schedule reports the score for that candidate. Without a hardware profile,
the checker verifies correctness and defers the objective.

```sh
bazel run //:tisa-check -- examples/sample/matmul_bounded.tisa \
  --shape M=2,K=2,N=2
```

The sample profile gives 231 cycles, within the 300-cycle limit.

### Estimate schedule cost on a hardware profile

The checker estimates cycles on the goal's declared target. Pass `--hardware PATH` to try another profile implementing the same ISA.

```sh
bazel run //:tisa-check -- examples/sample/matmul.tisa \
  --shape M=2,K=2,N=2
```

The [sample hardware profile](examples/sample/hardware.tisa) imports the ISA
and maps each state bank to a physical memory. Banks mapped to one memory
occupy disjoint, densely packed regions. The checker sums their declared sizes
in bytes, including tile dimensions. For example, `$host_i8` and `$host_i32`
together require 320 B of DRAM. Changing the hardware capacity leaves the
ISA's declared bank sizes in force.

Give each memory a `capacity` in B or KiB. To charge for accesses, also set
`read_latency`, `write_latency` and `bandwidth`. A request costs its latency
in cycles plus its byte length divided by bandwidth, rounded up.
`requests = per_row` (the default) issues one request per nonempty row.
`requests = contiguous` merges touching rows within one transfer. A
capacity-only memory contributes no separate access latency.

The checker recognizes direct view copies, including padded loads and cropped
stores, from their ISA equations. It counts the actual rows and columns
transferred at each schedule invocation. When both endpoint memories have
timing, it adds their read and write service times.

For whole i32 tiles, `unit clear { throughput = 4 i32/cycle }` clears four
elements per cycle. For i8 tile products with an optional i32 accumulator,
`unit mac { throughput = 2 MAC/cycle }` performs two multiply-accumulates
per cycle. The checker recognizes these equations by their operations and
tile shapes. It divides the work by the unit throughput and rounds up per
instruction. These rates include local operand access and writeback and
assume zero startup latency. A profile can still override an estimate or
model an unrecognized instruction with an explicit end-to-end cost.

With the sample profile, a 2×2×2 matmul costs **231 cycles**. The two loads
take 164 cycles, the store takes 62, and zero plus MMA take 5. The estimate
assumes serial execution and excludes host loop and instruction issue overhead.

### Suggest and apply schedule optimizations

Use the same shape and hardware profile for both modes.

```sh
bazel run //:tisa-check -- examples/sample/matmul.tisa \
  --shape M=2,K=2,N=4 --suggest

bazel run //:tisa-check -- examples/sample/matmul.tisa \
  --shape M=2,K=2,N=4 --optimize \
  > optimized.tisa
```

`--suggest` reports the estimated savings and shows a source diff.
`--optimize` writes a complete TISA file to stdout and reports the
estimated cycles on stderr. It uses an absolute import for the effective hardware profile so the result
can be saved in another directory. A rewritten schedule includes a shape
requirement for the exact dimensions used during verification.

The optimizer looks for repeated transfers with identical operands within
each loop execution. It tries moving one copy before the loop, proves the
candidate against the original goal and `may_overwrite` declarations, and
scores it using the same profile. It continues from the cheapest verified
improvement, checking at most 32 candidates, and returns the cheapest
eligible result it found. Goal cycle constraints apply to the returned
schedule, so an initial schedule can exceed the cycle budget.

For the sample above, the A tile can stay in scratchpad across two output
tiles. Hoisting the repeated load takes the estimate from 462 to 380 cycles.

### Build an index and select a schedule

A package can define several schedules for the same goal. Declare each one
with `implements` and put specialization guards on the schedule.

```tisa
schedule matmul_reuse_a implements matmul
  requires K == 2 && N > 0
{
  // placement and instruction declarations
}
```

Keep the goal beside its schedules or import it from another module with
`import goal matmul from "goal.tisa"`. The index uses the resolved module
path and declaration name for identity. Supply the package's complete
module list when building or refreshing its registrations.

```sh
bazel run //:tisa-check -- --index build/tisa/schedules.json \
  examples/sample/matmul_selection.tisa

bazel run //:tisa-check -- --index build/tisa/schedules.json \
  --select matmul --shape M=2,K=2,N=4
```

Selection uses the registered modules and checks each candidate's ISA,
shape guard, and tensor placements. The goal's `constraint` clauses filter the
verified candidates and `minimize cycles` chooses the cheapest one.
Without an objective, selection picks the first feasible schedule in ID
order. Use `--select 'path/to/module.tisa#matmul'` to disambiguate goal names.
The command prints the selected schedule ID and its estimated cycles on stdout.
Candidate decisions and cache usage appear on stderr.

The JSON index stores verification results and estimated metrics for each
evaluation. A proof depends on the goal computation, schedule and placements,
concrete shape, transitive ISA sources, and compiled verifier version.
The cost entry also depends on the hardware profile and cost model.
Changing DRAM latency recomputes the estimates using cached proofs.
Changing a goal's cycle budget or objective reruns selection using cached
proofs and estimates.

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
