# Gemmini example

The Python example models weight-stationary matmul on a 2×2 Gemmini mesh,
including strided transfers and partial tiles. It supports dimensions from
1 through 4 and estimates cycles with a serial hardware model.

Run from the repository root.

```sh
uv run --locked python -m examples.gemmini.run
uv run --locked python -m examples.gemmini.run --shape 3 3 3 --emit-c matmul.c --emit-asm matmul.S
```

Both exported files define
`void gemmini_matmul(const int8_t *A, const int8_t *B, int32_t *C)`.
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

Gemmini revision `b82d49cc` can hit an accumulator assertion with this
configuration. The [timing bug notes](hardware/hardware-bug.md) describe the
issue and the historical patch.

The [standalone TVM/Gemmini sample](../../integrations/tvm_gemmini/README.md)
provides an end-to-end matmul and ReLU test on this simulator.
