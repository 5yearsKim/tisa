# tisa

tisa specifies tensor accelerator instruction semantics. The
[sample instruction file](examples/sample/instructions.tisa) defines the toy
instructions and imports the shared bank layout from
[its state file](examples/sample/state.tisa). The
[Gemmini example](examples/gemmini/README.md) models a weight-stationary command
sequence and its data movement. Import paths are relative to each instruction
file. The caller supplies the initial bank values.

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
# tisa
# tisa
