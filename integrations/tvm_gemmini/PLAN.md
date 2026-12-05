# Direct TVM → Gemmini sample

This plan describes the original SDK experiment. The current integration
selects and exports kernels through TISA. [Integration README](README.md)

Build a standalone sample in this directory that compiles a TVM Relax graph, offloads one signed integer matmul to Gemmini, and checks the result on the Chipyard simulator. TVM compiles the following ReLU for the Rocket CPU. The sample depends on Apache TVM, the Gemmini software headers, a RISC-V toolchain, and Chipyard. It has no TISA build or runtime dependency.

## First workload

Target the repository's [HwisaGemminiDim2Config](../../examples/gemmini/hardware/HwisaGemminiDim2Config.scala). Start with dense row-major `int8[2,2] × int8[2,2] → int32[2,2]`. This fits one hardware tile and exercises the interface without introducing tiling or partial-sum accumulation.

| Tensor | Values by row |
| --- | --- |
| A | `[[16, -3], [-20, 4]]` |
| B | `[[12, -9], [2, 5]]` |
| Expected matmul | `[[186, -159], [-232, 200]]` |
| Expected ReLU | `[[186, 0], [0, 200]]` |

The fixture detects accidental narrowing to eight bits. Checking the intermediate result also catches negative-value errors that ReLU would hide.

## Implementation order

1. **Establish the host baseline.** Add a local `pyproject.toml` and uv lockfile using the repository-tested `apache-tvm==0.27.0.post1`. In `src/tvm_gemmini/model.py`, build the Relax graph with `out_dtype="int32"`. Run it on LLVM through the host Relax VM and compare its output with NumPy, widening the inputs before multiplication. Give the graph builder shape parameters so the fallback test can use a different shape.

2. **Prove the hardware kernel on its own.** In `src/tvm_gemmini/native/gemmini_matmul.c`, implement a three-pointer kernel using the Gemmini RoCC software interface. Use the weight-stationary matmul path with full-width accumulator output, identity scaling, no bias, and no activation. Fence before the CPU reads the result. Cross-compile a small driver and run the fixture on the DIM=2 Verilator simulator before connecting TVM. The simulator and generated parameter header must come from the same hardware configuration. The local SDK's default header specifies `DIM=16`. Stage the DIM=2 header at the include path the SDK expects in the build directory and compile-time check `DIM`, `elem_t`, and `acc_t`. Keep the Chipyard checkout untouched.

3. **Connect Relax to the kernel.** In `src/tvm_gemmini/backend.py`, use `FuseOpsByPattern` with a `gemmini.matmul` pattern and a predicate for the exact rank, static shape, and dtypes above. Register `relax.ext.gemmini` for `RunCodegen`. For each partition, emit a C++ external module exporting the TVM packed function for that partition's `global_symbol`. The wrapper should validate the three DLTensors, honor byte offsets, check compact CPU-accessible buffers and alignment, and call the C kernel through its C ABI. Test that the supported graph has exactly one Gemmini call after lowering and that ReLU remains in TVM. A graph with a three-column RHS should stay on TVM and match NumPy on the host.

4. **Link and execute the compiled functions on Chipyard.** In `src/tvm_gemmini/chipyard.py`, build the partitioned graph for RV64 LLVM. Cross-compile the hardware kernel and link it with the TVM-generated objects and a small `src/tvm_gemmini/native/main.cc` driver into an HTIF ELF. The driver should call the exported matmul function and pass its output to the TVM-generated ReLU function. Compare all four elements after each call. Report the stage, index, expected value, and observed value on failure. The sample’s native driver implements the packed calling convention. This milestone exercises both compiled functions directly on bare metal. Full Relax VM execution is covered on the host.

5. **Make the sample reproducible.** Add `tests/test_sample.py` for the host numerical and partition checks. In `README.md`, document the two commands below, how to obtain matching hardware headers, the tested Chipyard/Gemmini revision, and the expected simulator message. Accept explicit compiler, SDK, parameter-header, and simulator paths. An explicitly requested simulator run should exit unsuccessfully on a missing prerequisite, timeout, simulator failure, or numerical mismatch.

## Proposed commands and acceptance criteria

Run from `integrations/tvm_gemmini/` once implemented. The environment variables below name local toolchain and hardware artifacts.

```sh
uv run --locked pytest -q tests
uv run --locked tvm-gemmini \
  --cc "$RISCV_CC" --cxx "$RISCV_CXX" \
  --gemmini-sdk "$GEMMINI_ROCC_TESTS" --params "$GEMMINI_DIM2_HEADER" \
  --simulator "$GEMMINI_SIM"
```

The host suite must pass on a machine with LLVM and the pinned Python environment. The simulator run must show one Gemmini matmul partition, link the RoCC kernel, execute both stages, and print `TVM Gemmini matmul + ReLU passed` only after both numerical comparisons succeed. Both commands run independently of the TISA package.
