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

Run the overlapping slice copy example from the repository root.

```sh
bazel run //:tisa -- examples/sample/instructions.tisa slice_copy 1 0 4 -- \
  spad=1,2,-3,4,5,-6,7,8 acc=0,0,0,0,0,0,0,0 buf=10,20,30,40,50,60
```

The result includes `buf=10,10,20,30,40,60` and the original `spad` and
`acc` values. Operands follow the declaration order.
Supply each state bank once as `BANK=v1,v2,...`. Flatten tile banks by tile,
then by row within each tile.

The C++ API exposes `LoadProgram` for files and `Parse` for self-contained source
in [parser.h](src/parser.h). See [semantics.h](src/semantics.h) for `Validate`
and `Execute`. Validation checks expression shapes,
access bounds, and declared regions under the instruction's preconditions.
Execution checks that results fit their destination element types before
committing all writes together.

Use `writes none` with no `ensures` clauses for an instruction that leaves
the modeled state unchanged.
# tisa
# tisa
