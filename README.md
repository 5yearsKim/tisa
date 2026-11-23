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

## Synthesize a workload

A workload specification binds StableHLO inputs and outputs to an ISA's
storage. The ISA supplies the candidate instructions. The report runner
checks the MLIR, builds a reference transition using the ISA's state
layout, and passes that transition to the synthesizer. Z3 checks that the
candidate sequence is legal and matches the reference on the whole final
state for every starting state that satisfies the declared assumptions.
The search tries zero, one, and two instructions in that order.

From the repository root, build the tools and run the attention score example.

```sh
bazel build //:tisa //:tisa-synthesize
uv run --no-project --with jaxlib==0.5.3 python tools/simulation_report.py \
  workloads/gemmini_attention_scores.json
```

The attention workload computes `Q × Kᵀ` for two queries and two keys. The
specification assumes a preconfigured, weight-stationary Gemmini with
key transposition enabled. It searches the selected
`matmul_compute_preloaded` instruction from the Gemmini ISA and proves the
call `matmul_compute_preloaded 0 2 2 0 0 0`. Replay gives
`[[2, 7], [6, 15]]`. [StableHLO computation](examples/workloads/attention_scores_i8.mlir) ·
[Gemmini bindings](workloads/gemmini_attention_scores.json)

| Workload | Search result |
| --- | --- |
| [Matmul](workloads/matmul_tile.json) | `zero 0`, then `mma 0 0 1` |
| [Matmul accumulation](workloads/matmul_accumulate.json) | `mma 0 0 1` |
| [2×2 convolution on a 2×3 image](workloads/convolution.json) | `convolve_at 0`, then `convolve_at 1` |
| [Gemmini stride setup](workloads/gemmini_strides.json) | `loop_ws_config_strides_ab 4 4`, then `loop_ws_config_strides_dc 4 4` |
| [Gemmini 2×2 by 2×4 matmul-add](workloads/gemmini_matmul_add.json) | No proved sequence with immediate `0`. Manual `loop_ws 1 0 0` replay matches the reference matrix. |

### Define a new goal

Use a JSON workload specification with `workload.isa` and a `workload.goal`
object. Paths are relative to the working directory. The attention score
example uses these bindings.

```json
{
  "source": "examples/workloads/attention_scores_i8.mlir",
  "input_tiles": ["spad[0]", "spad[1]"],
  "output_tile": "acc[0]"
}
```

- `source` points to a verified StableHLO function. The frontend supports
  signed i8 matrix multiplication with i32 results, optional i32
  accumulation, and single-channel 2D convolution with unit stride and
  no padding or dilation.
- `input_tiles` is in argument order. Bind each matrix to one tile or a
  list of tiles in row-major tile order. Use `output_tile` for the result,
  with the same ordering for multiple tiles. For convolution, use
  `input_slices` and `output_slice` to bind flat row-major buffers.
- `assumptions` maps scalar registers to their required initial values.
  All other initial storage is symbolic. For final machine-state effects,
  `registers` maps scalar registers to an integer or to
  `{"operand": 0}` for the first entry of `workload.operands`.
  `tile_copies` describes final tiles copied from initial tiles, with
  optional transposition. A register-only goal can omit `source`.
- `workload.immediates` and `workload.operands` supply candidate operand
  values. Optional `workload.candidate_instructions` restricts which
  instructions in the ISA are searched.

Handwritten reference transitions can still be passed directly to the
low-level CLI. Both programs use the same ISA state layout. Goal operands
are passed in declaration order and are also included in the candidate
operand pool.

```sh
bazel run //:tisa-synthesize -- ISA.tisa GOAL.tisa [GOAL_OPERAND ...] [-- IMMEDIATE ...]
```

C++ callers can supply a reference Core transition or a tensor
`SynthesisGoal`. The [matmul helper](src/workloads/matmul_goal.h) builds the
tensor form for resident tiles.

### Read the simulation report

The runner saves `outputs/<specification-name>.json` by default. Use
`--output` to choose a different path. The report includes the workload,
log, final output, and the ordered `synthesized_instructions`.
A proved zero-instruction sequence is `[]`. An unsuccessful search
records `null`.

Supply `simulation.initial_state` to replay the sequence. With
`simulation.zero_initialize: true`, missing banks start at zero. Selected
banks still require a full list of values, and scalar registers must
agree with the declared assumptions. Set `simulation.instructions` to
replay a manual sequence. The log identifies the source of each command.

By default, replay compares the whole state to the reference. For matrix
output, `simulation.output` supplies a bank, a dtype, and a matrix of
zero-based indices into the flat bank. Replay then compares the selected
elements. The Z3 proof still compares the whole final state. The runner
exits with status `1` if a requested replay fails or a synthesis-only run
produces no proof.

## Compile a StableHLO matmul for Gemmini

The prototype imports one static, rank-two signed i8 matmul with i32
accumulation. The StableHLO frontend uses MLIR to verify two
`stablehlo.convert` operations followed by `stablehlo.dot_general`. It passes
the shapes and contraction axes to the C++ compiler, which constructs
a TISA Core workload. ANTLR4 parsing lives in `//src/parser`. The separate
`//src/frontends/tisa` library lowers validated instruction equations to
Core transitions.

The backend uses the Gemmini 2×2 profile. It supports one output tile,
up to two reduction tiles, and at most one transposed input. A bounded
search finds an output-producing command and uses ISA effects to synthesize
its setup. It proves the full sequence from an arbitrary entry state,
checking the result for all signed i8 inputs and preserving host memory
outside the output. The emitter encodes the proved commands as RV64 assembly.
The C++ tests replay the commands on nonzero inputs and compare the Core and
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
bytes. The function returns early for null pointers, overlapping or wrapping
ranges, or a misaligned output pointer. Callers supply allocated buffers of
the required sizes. To link and run the included smoke test, use an RV64
toolchain and a Gemmini-enabled Spike extension configured for 2×2 signed i8
inputs and i32 accumulators, RoCC custom-3, and full-width accumulator readback.
Use the `pk` that comes with that Spike toolchain.

```sh
riscv64-unknown-elf-gcc -std=c11 -O2 examples/workloads/matmul_smoke.c \
  matmul.S -o matmul.elf
spike --extension=gemmini /path/to/pk matmul.elf
```

If the Gemmini extension is a separate shared library, pass
`--extlib=/path/to/libgemmini.so` to Spike. The smoke test checks the
result `[[11, 1], [3, -1]]`, the neighboring output value, and a repeat call.

Run the C++ tests with `bazel test //...`. Build the three command-line
tools and run the StableHLO import and synthesis report tests with the
optional MLIR dependency.

```sh
bazel build //:tisa //:tisa-compile //:tisa-synthesize
uv run --no-project --with jaxlib==0.5.3 python -m unittest discover -s tests -p '*_test.py'
```
