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
For `3 3 3`, keeping one output tile costs 264 estimated cycles and 16 tile
loads in either traversal order. Weight reuse costs 250 estimated cycles and
12 tile loads.

The [Gemmini timing profile](hardware_mapping.py) uses measured DMA timings and
preload/compute latency. Engines overlap when the modeled state
accesses allow it. The timing model assumes unlimited queues and releases state
accesses at operation completion. Each paired preload/compute counts as two
commands at submission and contributes its latency to the compute opcode in
the breakdown. The estimate for the whole schedule is the last completion cycle.
See [Measure engine timing](#measure-engine-timing) for the probe and validation.

## Native convolution loop

The `conv2d` goal calls the portable convolution contract with signed int8
tensors bound to Gemmini's DRAM state bank. It computes valid, stride-one CNN
cross-correlation of an image and square filter. Each output is the signed sum
of the products, clipped to [−128, 127]. The schedule supports one batch, one input and output
channel, 1×1 or 2×2 filters, identity scaling, and no bias, activation, or pooling.
The input, filter, and output together must fit the 32-byte modeled DRAM bank.
A 2×2 window and its filter use eight scratchpad rows, exactly half of the
DIM=2 scratchpad available for double buffering.
[Portable convolution](../../src/tisa/goals/library/conv2d.py)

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

## Measure engine timing

The calibration used Chipyard `a7946ede`, Gemmini `b82d49cc` with the
[DIM=2 patch](hardware/chipyard-dim2.patch), and Verilator 5.022.
The [probe](calibration/probe.c) verifies its results and sweeps 1×1 through
2×2 DMA tiles, legal strides through four elements, and two offsets with warm
buffers. It also verifies isolated preload/compute pairs for every tile shape
and depth, with fresh or reused weights and with or without accumulator addition.

DMA service starts at command-tracker allocation. Execute service starts when
the execute controller begins the pair. Latency ends when the reservation station
sees completion. Queue wait is measured from reservation-station acceptance to
service start, using the second accepted command for a pair. Start spacing is
measured with an independent DMA command already admitted before the previous
one starts.

| Operation | Tile rows | Service latency | Start interval | Isolated queue wait |
|---|---:|---:|---:|---:|
| `mvin` | 1 | 20 | 2 | 2 |
| `mvin` | 2 | 21 | 2 | 2 |
| `mvout` | 1 | 2 | 4 | 2 |
| `mvout` | 2 | 3 | 5 | 2 |
| Preload/compute pair | 1 or 2 | 10 | — | 3 |

The timing profile uses the measured DMA values and pair latency. Two-row
loads occasionally took 22 cycles across the two waveform runs, with a median
of 21. The model's 3-cycle execute interval and its timings for configuration,
standalone execute commands, and convolution are illustrative. Queue wait is reported separately
from service latency. A store's completion here is the reservation-station
event. Host-visible kernel timing also includes the final fence and store drain.

After applying the patch and installing the config as above, run from the
repository root with `chipyard` set to the checkout path.

```sh
work="$PWD/build/gemmini-calibration"
sdk="$chipyard/generators/gemmini/software/gemmini-rocc-tests"
sim_dir="$chipyard/sims/verilator"
(cd "$chipyard" && source env.sh && make -C sims/verilator debug CONFIG=HwisaGemminiDim2Config)
mkdir -p "$work/include"
cp "$sdk/include/gemmini_params_hwisa_dim2.h" "$work/include/gemmini_params.h"
"$chipyard/.conda-env/riscv-tools/bin/riscv64-unknown-elf-gcc" \
  -O2 -ffunction-sections -fdata-sections -march=rv64gc -mabi=lp64d \
  -specs=htif.specs -Wl,--gc-sections -I"$work" -I"$sdk" \
  examples/gemmini/calibration/probe.c -o "$work/probe.elf"
(cd "$sim_dir" && ./simulator-chipyard.harness-HwisaGemminiDim2Config-debug \
  +permissive +max-cycles=1000000 "+loadmem=$work/probe.elf" \
  "+vcdfile=$work/probe.vcd" +permissive-off "$work/probe.elf") > "$work/probe.log" 2>&1
uv run --locked python -m examples.gemmini.calibration.measure \
  "$work/probe.vcd" "$work/probe.log" > "$work/measurements.json"
```

The following validation runs used the exported kernels with warm buffers.
The waveform count runs from acceptance of the first load configuration to
the last command completion. The output checks passed for all kernels.

| Shape | Schedule | Original estimate | Calibrated estimate | Waveform |
|---|---|---:|---:|---:|
| 3×3×3 | Either output traversal | 143 | 264 | 307 |
| 3×3×3 | Weight reuse | 122 | 250 | 264 |
| 4×4×4 | Either output traversal | 143 | 269 | 312 |
| 4×4×4 | Weight reuse | 122 | 255 | 268 |
| 1×2×3 | Output-stationary schedule | 41 | 70 | 92 |
| 1×2×3 | Weight-stationary schedule | 41 | 68 | 90 |
