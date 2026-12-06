# TVM Relax offload through TISA

This sample compiles a signed `int8` matrix multiplication with an `int32`
result, followed by ReLU. The Relax BYOC adapter asks TISA for a verified
schedule for the static dimensions. It exports the selected Gemmini kernel as C
and links it with the TVM-generated packed wrapper and Rocket CPU code for
ReLU. If TISA has no eligible schedule, Relax keeps the original matmul.

The [Gemmini target package](../../examples/gemmini/README.md) supplies the ISA,
schedules, cycle model, and C exporter used by the integration. The
adapter expects compact row-major CPU buffers and a separate output.

## Bring a vendor SDK

Depend on the [`tisa-adapter` package](../../src/tisa_adapter) and create
a `NativeMatmulBackend` with a unique identifier, a configured TISA
target, and an export callback. Pass `goal=matmul` if the target defines its
own signed i8 to i32 matmul goal, as Gemmini does. The adapter handles TVM pattern matching,
schedule selection, and packed-call code generation.

```python
from tisa_adapter.native import NativeMatmulBackend
from tvm_gemmini.backend import emit_kernels, lower, partition_with_report

backend = NativeMatmulBackend("my_accelerator", target, export_matmul)
partitioned, report = partition_with_report(relax_module, backend=backend)
link_inputs = emit_kernels(partitioned, output_directory, backend=backend)
lowered = lower(partitioned)
```

The callback has the signature `export_matmul(schedule, shape, directory,
symbol)`. It receives the verified schedule and returns a tuple of files for
the final link, such as assembly, C sources, or SDK objects. Those files must
provide the requested C symbol with the signature below.

```c
void symbol(const int8_t *a, const int8_t *b, int32_t *c);
```

`a`, `b`, and `c` hold dense row-major matrices with shapes `(M, K)`,
`(K, N)`, and `(M, N)`. The kernel must finish writing `c` before returning.
An SDK shim can use the vendor's existing launch and synchronization calls.
Link the returned files and any SDK libraries with the TVM build. Use the
same backend when partitioning and exporting. [Gemmini hook](../../examples/gemmini/target.py)

## Convolution

`offload_conv2d` recognizes a static NCHW/OIHW Relax convolution with int8
inputs, int32 accumulation, clipping to [−128, 127], and a final int8 cast.
For a supported shape it verifies the TISA schedule, replaces the region with
a TIR call to the exported C symbol, and returns its source for linking.
Other convolutions follow the original Relax path. The DIM=2 example supports
a single batch and channel, square filters of width 1 or 2, unit stride and
dilation, zero padding, and up to 32 bytes across the three compact buffers.

```python
from tvm_gemmini.conv2d import offload_conv2d
from tvm_gemmini.model import make_conv2d_graph

mod, sources = offload_conv2d(make_conv2d_graph(h=3, w=4, kernel=2), "build")
```

Build `mod` with `relax.build` for the RISC-V target. Compile the returned
C sources with the matching Gemmini SDK and link their objects with the TVM
module. To run this end to end, use the Chipyard invocation below with
`--conv2d --shape 3 4 2`. Here the dimensions are input height, input width,
and filter size. The driver calls TVM's packed function and checks each
output against a scalar convolution.

## Inspect offload coverage

The report lists Relax matmuls by function and position within that function.
It includes the selected schedule, estimated candidate cycles when available,
and reasons for fallback, such as a dynamic shape or an unsatisfied schedule
guard. The example can print the report without a cross-compiler or simulator.

```sh
uv run --locked tvm-gemmini --report-only --shape 5 2 2
```

## Host tests

Run from `integrations/tvm_gemmini/`. uv uses Python 3.11 by default and installs
the locked TVM and TISA dependencies.

```sh
uv run --locked pytest -q
```

The tests check that aligned and partial-tile workloads select and export an
offload kernel. They also run an out-of-range workload through TVM's normal
CPU compilation path and compare the result with NumPy.

## Chipyard tests

Use the `HwisaGemminiDim2Config` Verilator simulator and a bare-metal RISC-V GCC
toolchain with `htif.specs`. Supply the Gemmini SDK root and the generated
DIM=2 parameter header from the same simulator configuration.
Gemmini revision `b82d49cc` needs the DIM=2 execute-controller fix.
[Chipyard build instructions](../../examples/gemmini/README.md#build-and-benchmark-with-chipyard)
· [DIM=2 timing notes](../../examples/gemmini/hardware/hardware-bug.md)

For a Chipyard checkout alongside this repository, run the following from
`integrations/tvm_gemmini/`. Adjust the Chipyard and toolchain paths for your
installation.

```sh
chipyard="$(realpath ../../../chipyard)"
toolchain="$chipyard/.conda-env/riscv-tools/bin"
gemmini_sdk="$chipyard/generators/gemmini/software/gemmini-rocc-tests"
for size in 2 3; do
  uv run --locked tvm-gemmini \
    --shape "$size" "$size" "$size" \
    --cc "$toolchain/riscv64-unknown-elf-gcc" \
    --cxx "$toolchain/riscv64-unknown-elf-g++" \
    --gemmini-sdk "$gemmini_sdk" --params "$GEMMINI_DIM2_HEADER" \
    --simulator "$chipyard/sims/verilator/simulator-chipyard.harness-HwisaGemminiDim2Config" \
    --output "build/matmul_relu_${size}.elf" || break
done
```

The runner prints the selected schedule. The bare-metal driver calls the
TVM packed functions directly and compares both the matmul and ReLU results
against a scalar reference. The runner saves the ELF after those checks pass.

Use `--kernel-only --gemmini-sdk PATH --params HEADER` for the separate
2×2 SDK smoke test. Supply the `gemmini-rocc-tests` root and the DIM=2
parameter header from the same simulator configuration.
