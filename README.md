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
bazel run //:tisa -- examples/sample/instructions.tisa slice_copy 1 0 4 -- \
  spad=1,2,-3,4,5,-6,7,8 acc=0,0,0,0,0,0,0,0 buf=10,20,30,40,50,60
```

The result includes `buf=10,10,20,30,40,60` and the original `spad` and
`acc` values. Operands follow the declaration order.
Supply each state bank once as `BANK=v1,v2,...`. Flatten tile banks by tile,
then by row within each tile.

The C++ API exposes `load_program` for files and `parse` for self-contained
source in [parser.h](src/parser/parser.h). See [semantics.h](src/isa/semantics.h)
for `validate` and `execute`. Validation checks expression shapes,
access bounds, and declared regions under the instruction's preconditions.
Execution checks that results fit their destination element types before
committing all writes together.

Use `writes none` with no `ensures` clauses for an instruction that leaves
the modeled state unchanged.

## Synthesize a resident tile operation

The synthesizer searches instruction sequences from shortest to longest, up to
two instructions. It binds the inputs to slots in `spad` and the output to a
slot in `acc`. Z3 checks the composed TISA Core effects for all initial states
that fit the declared types. A sequence must satisfy each precondition, produce
the requested output, and preserve every element outside the output tile at
completion.

```sh
bazel run //:tisa-synthesize -- "$PWD/examples/sample/instructions.tisa" matmul 0 1 0
bazel run //:tisa-synthesize -- "$PWD/examples/sample/instructions.tisa" matmul-accumulate 0 1 0
```

The first command prints `zero 0` followed by `mma 0 0 1`. The second prints
only `mma 0 0 1`, since `matmul-accumulate` includes the original output tile
in the computation. The numbers passed to the CLI select the left input,
right input, and output slots in that order. The search tries those values as
instruction operands. You can append more immediate values to widen the search.

This path emits TISA instruction names and operands. It searches rectangular
accesses and loops whose bounds can be resolved from the chosen operands and
known values. It accepts a sequence only when Z3 proves it correct.

## Compile a StableHLO matmul for Gemmini

The prototype imports one static, rank-two signed i8 matmul with i32
accumulation. The StableHLO frontend uses MLIR to verify two
`stablehlo.convert` operations followed by `stablehlo.dot_general`. It passes
the shapes and contraction axes to the C++ compiler, which constructs
a TISA Core workload. ANTLR4 parsing lives in `//src/parser`. The separate
`//src/frontends/tisa` library lowers validated instruction equations to
Core transitions.

The backend uses the Gemmini 2×2 profile. It supports one output tile,
up to two reduction tiles, and at most one transposed input. It selects
one `loop_ws` template, checks the command sequence on zero inputs, and
uses the ISA's encoding declarations to emit RV64 assembly. The C++ tests
compare nonzero outputs against the workload and compare the Core and
TISA executors after each command.

Build the compiler and import the example with [uv](https://docs.astral.sh/uv/).
The importer declares its MLIR bindings dependency in the script.

```sh
bazel build //:tisa-compile
uv run --no-project src/frontends/stablehlo/import_workload.py \
  examples/workloads/matmul_i8.mlir --isa examples/gemmini/instructions.tisa \
  > matmul.S
```

The assembly defines `void tisa_matmul(const int8_t* a, const int8_t* b,
int32_t* c)`. Supply separate dense row-major buffers accessible to Gemmini.
For this workload their sizes are eight bytes, eight bytes, and sixteen
bytes. To link and run the included smoke test, use an RV64 toolchain and
a Gemmini-enabled Spike extension configured for 2×2 signed i8 inputs and
i32 accumulators, RoCC custom-3, and full-width accumulator readback.
Use the `pk` that comes with that Spike toolchain.

```sh
riscv64-unknown-elf-gcc -std=c11 -O2 examples/workloads/matmul_smoke.c \
  matmul.S -o matmul.elf
spike --extension=gemmini /path/to/pk matmul.elf
```

If the Gemmini extension is a separate shared library, pass
`--extlib=/path/to/libgemmini.so` to Spike. The smoke test checks the
result `[[11, 1], [3, -1]]`, the neighboring output value, and a repeat call.

Run the compiler tests with `bazel test //...`. After building the compiler,
run the StableHLO import and CLI tests with the optional MLIR dependency.

```sh
uv run --no-project --with jaxlib==0.5.3 python tests/stablehlo_test.py
```
