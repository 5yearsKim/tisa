# Gemmini example

The Python example verifies and compares two schedules on a 2×2 Gemmini mesh.
One reuses weights across output row tiles. The other holds one output tile
in the accumulator until its reduction is complete. Both support dimensions
from 1 through 4, including partial tiles. The runner selects a verified
schedule using a serial cycle estimate and can export the winner.

Run from the repository root.

```sh
uv run --locked python -m examples.gemmini.run
uv run --locked python -m examples.gemmini.run --shape 3 3 3 --emit-c matmul.c
```

The CLI exports
`void gemmini_matmul(const int8_t *A, const int8_t *B, int32_t *C)`.
From Python, call `schedule.export(path, shape=shape)` on a Gemmini schedule.
The C function uses the schedule name by default. Set `symbol=` to choose
another name. TISA takes the arguments from the schedule's goal and renders
each instruction's `@gemmini.instruction(c=...)` template.
Gemmini declares a stride of two rows per scratchpad or accumulator slot.
The compute calls pass
`rows=` and `cols=` explicitly, and the instruction checks them against
the shape set by preload. The exporter resolves host addresses through
tensor placements and configures the store stride before moving a tile out.
When calling `schedule.export()` directly, use a schedule verified for that
shape. The runner verifies schedules during selection before exporting.

The [project README](../../README.md#export-a-gemmini-kernel) describes compilation
and the buffer contract. [Instructions](instructions.py), [goal](goal.py),
[schedule](schedule.py), and [hardware model](hardware.py) define the example.

## Build and benchmark with Chipyard

The checked-in [Chipyard configuration](hardware/HwisaGemminiDim2Config.scala)
uses a 2×2 signed array, 16 scratchpad rows, and 8 accumulator rows.
From this repository's root, install the configuration in a sibling Chipyard
checkout and build its simulator.

```sh
chipyard=$(realpath ../chipyard)
cp examples/gemmini/hardware/HwisaGemminiDim2Config.scala \
  "$chipyard/generators/chipyard/src/main/scala/config/"
(cd "$chipyard" && source env.sh && make -C sims/verilator CONFIG=HwisaGemminiDim2Config)
```

For Gemmini revision `b82d49cc`, apply the DIM=2 execute-controller
fix to the Gemmini checkout before building the simulator. The
[timing bug notes](hardware/hardware-bug.md) explain the stalls and
accumulator hazards the fix addresses.

The [TVM/Gemmini integration](../../integrations/tvm_gemmini/README.md) runs
matmul and ReLU on this simulator using a kernel exported from a TISA schedule.
