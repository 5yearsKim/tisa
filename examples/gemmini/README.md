# Gemmini example

The Python example verifies and compares two schedules on a 2×2 Gemmini mesh.
One reuses weights across output row tiles. The other holds one output tile
in the accumulator until its reduction is complete. Both support dimensions
from 1 through 4, including partial tiles. The runner ranks verified matmul
schedules with an engine timing model and can export the winner.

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
[schedule](schedule.py), and [hardware resources](hardware.py) define the example.

## Compare generated matmul schedules

```sh
uv run --locked python -m examples.gemmini.run --shape 3 3 3 --compare
uv run --locked python -m examples.gemmini.run --shape 3 3 3 \
  --schedule matmul_output_by_column --emit-c columns.c
```

The comparison starts with `matmul_output_stationary`. It reorders the named
`output_tiles` loop to generate `matmul_output_by_column`. It also uses the
vendor's weight-reuse loop and allows it to use multiple accumulator tiles to
generate `matmul_reuse_weights`. Each candidate is verified independently at the
requested shape. The report shows estimated cycles and tile loads, and an
explicit `--schedule` lets you export any verified candidate for measurement.
For `3 3 3`, keeping one output tile costs 143 estimated cycles and 16 tile
loads in either traversal order. Weight reuse costs 122 estimated cycles and
12 tile loads.

The [Gemmini timing profile](hardware_mapping.py) uses illustrative load, execute, and
store latencies and start intervals. Engines overlap when the modeled state
accesses allow it. The timing model assumes unlimited queues and releases state
accesses at operation completion. Each paired preload/compute counts as two
commands at submission and contributes its latency to the compute opcode in
the breakdown. The estimate for the whole schedule is the last completion cycle.
Use the [Chipyard setup](#build-and-benchmark-with-chipyard) to calibrate these
inputs against the configured simulator.

## Native convolution loop

The `conv2d` goal computes valid, stride-one CNN cross-correlation of a signed
int8 image and square filter. Each output is the signed sum of the products,
clipped to [−128, 127]. The schedule supports one batch, one input and output
channel, 1×1 or 2×2 filters, identity scaling, and no bias, activation, or pooling.
The input, filter, and output together must fit the 32-byte modeled DRAM bank.
A 2×2 window and its filter use eight scratchpad rows, exactly half of the
DIM=2 scratchpad available for double buffering.

Run from the repository root with input height, input width, and filter size.

```sh
uv run --locked python -m examples.gemmini.run --op conv2d --shape 3 4 2 --emit-c conv.c
```

This exports `void gemmini_conv2d(const int8_t *X, const int8_t *F, int8_t *Y)`.
Supply compact row-major buffers and a separate output of shape
`(H - K + 1, W - K + 1)`. For each output pixel the schedule issues
`loop_conv_ws_config_1` through `loop_conv_ws_config_6` followed by
`loop_conv_ws`. Each maps to one native loop opcode. The C exporter also sets
the execute mode and store stride. The verifier treats the local memories and
load/execute registers used by the loop as clobbered. The timing profile prices
each native launch as one execute operation with an illustrative fixed latency
for the supported filter sizes.

The [TVM convolution example](../../integrations/tvm_gemmini/README.md#convolution)
links the exported C kernel to a Relax graph.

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
