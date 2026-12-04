# Direct TVM Relax offload to Gemmini

This sample compiles a 2×2 signed `int8` matmul with an `int32` result, followed by ReLU. The Relax backend offloads the matmul to a C kernel that issues Gemmini RoCC instructions. TVM compiles ReLU for the Rocket CPU. Chipyard runs both exported functions and checks each result against the reference. The sample uses its own uv environment and runs independently of TISA.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/tvm_gemmini/model.py` | Relax matmul and ReLU graph |
| `src/tvm_gemmini/backend.py` | Gemmini partitioning and TVM external code generation |
| `src/tvm_gemmini/cli.py` and `chipyard.py` | Command-line arguments, RV64 build, and simulator execution |
| `src/tvm_gemmini/native/` | RoCC kernel, TVM packed function template, and bare-metal driver |
| `tests/` | Host VM, offload, and CPU fallback tests |

## Host tests

Run from `integrations/tvm_gemmini/`. uv uses Python 3.11 by default and installs the locked TVM and FFI packages.

```sh
uv run --locked pytest -q
```

The tests compare the host Relax VM with NumPy, check that exactly one call is offloaded, and verify that an unsupported shape still runs on the CPU.

## Chipyard test

Use the `HwisaGemminiDim2Config` Verilator simulator, its generated `gemmini_params_hwisa_dim2.h`, the Gemmini checkout's `gemmini-rocc-tests` SDK, and a bare-metal RISC-V GCC toolchain with `htif.specs`. The repository documents how to build this simulator. [Chipyard build instructions](../../examples/gemmini/README.md#build-and-benchmark-with-chipyard)

The DIM=2 header is emitted into `generators/gemmini/software/gemmini-rocc-tests/include/` when Chipyard elaborates the configuration. Use the header from the same configuration and revision as the simulator. The SDK's default `gemmini_params.h` is for DIM=16 in the tested checkout. The runner stages the supplied header in a temporary directory.

For a Chipyard checkout alongside this repository, run the following from `integrations/tvm_gemmini/`. Adjust the toolchain directory to match your installation.

```sh
chipyard="$(realpath ../../../chipyard)"
toolchain="$chipyard/.conda-env/riscv-tools/bin"
sdk="$chipyard/generators/gemmini/software/gemmini-rocc-tests"
uv run --locked tvm-gemmini \
  --cc "$toolchain/riscv64-unknown-elf-gcc" \
  --cxx "$toolchain/riscv64-unknown-elf-g++" \
  --gemmini-sdk "$sdk" \
  --params "$sdk/include/gemmini_params_hwisa_dim2.h" \
  --simulator "$chipyard/sims/verilator/simulator-chipyard.harness-HwisaGemminiDim2Config"
```

The runner prints the Gemmini partition name, then `TVM Gemmini matmul + ReLU passed` after both results match. It saves the verified ELF to `build/matmul_relu.elf`. Add `--kernel-only` to run the standalone C kernel on the same fixture. The bare-metal driver calls the generated packed matmul and ReLU functions directly. The host tests exercise the full Relax VM.

Verified with TVM `0.27.0.post1`, the local Chipyard `a7946ede` toolchain and DIM=2 simulator, and Gemmini SDK from `b82d49cc`.
