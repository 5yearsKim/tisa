# TVM Relax BYOC for TISA

This uv project maps supported Relax operations to TISA goals. The BYOC partitioner
asks `tisa-check` to select an exportable schedule from the target package.
TVM compiles operations for which the package has no eligible schedule.
Code generation embeds the selected kernel in a TVM external module.

The [shared matmul goal](../../examples/goals/matmul.tisa) describes static,
rank-2 signed `int8` inputs with a wrapping `int32` result. The default
Gemmini package covers `1 ≤ M,K ≤ 4` and `N = 2` through its schedule guards.
For the shared host-pointer ABI, the wrapper checks at runtime
that the buffers are compact, disjoint, CPU-accessible, and aligned for their
element types. Nonzero DLTensor byte offsets are supported. Use one active
invocation per Gemmini accelerator.

## Setup

From the repository root, build the checker and sync the integration project.
The uv lockfile pins the TVM and FFI versions used by the adapter.

```sh
bazel build //:tisa-check
uv sync --project integrations/tvm --locked
uv run --project integrations/tvm pytest integrations/tvm/tests
```

The Python tests run the same Relax graph with the Gemmini and sample packages
and check TVM's CPU fallback. They run the sample emitter's generated C++ on
the host and substitute native scalar kernels for Gemmini RV64 instructions
when running Gemmini's partitions in the host VM.

## Use the adapter in a Relax build

```python
from tvm import relax
from tisa_byoc import partition_for_tisa, run_codegen

partitioned = partition_for_tisa(
    relax_module, package="/path/to/target.toml", checker="/path/to/tisa-check"
)
lowered = run_codegen(partitioned)
executable = relax.build(lowered, target=tvm_target)
```

A package supplies a TISA hardware profile, schedule modules, and the name of
a `tisa-check --emit-kernel` emitter. Paths are relative to the manifest.
The hardware profile imports its ISA, and the schedules import the shared
goal. The optional `abi` field defaults to `matmul_host`, which accepts two
input pointers and one output pointer in CPU-accessible memory.

The [Gemmini package](../../examples/gemmini/tvm/targets/gemmini.toml) emits
RV64 assembly. Build its graph for RV64 and link it with a RISC-V compiler.
The [sample package](../../examples/sample/tvm/matmul.toml) emits portable C++
that executes the sample ISA schedule in software. Build its graph with
`tvm_target = "llvm"` and link it with a host C++ compiler. Both packages
use the same Relax graph and TVM host wrapper.

## Offload 2-D convolution

The [conv2d goal](../../examples/goals/conv2d.tisa) accepts static signed
`int8` NHWC input, signed `int8` HWIO weights, and a signed `int32` NHWC result.
It specifies a sliding dot product with wrapping accumulation, implicit zero
padding, and independent channel groups. Kernel height and width, both
strides, all four padding values, both dilations, and the number of groups
are parameters. The contract uses two-dimensional views of the compact
buffers. In HWIO, the input channel axis contains the channels per group.

Build an ordinary Relax `nn.conv2d` with `data_layout="NHWC"`,
`kernel_layout="HWIO"`, and `out_dtype="int32"`. Pass the resulting module to
`partition_for_tisa` and `run_codegen` as above.

- Use `examples/sample/tvm/conv2d.toml` with an LLVM host target to run the
  generated sample kernels. Its schedule supports padding, dilation and
  groups when the image and weights together fit in 64 bytes and the
  output fits in 64 elements.
- The Gemmini packages use a [schedule](../../examples/gemmini/schedules/conv2d/conv2d.tisa)
  built from Gemmini tile instructions. It requires zero padding and two
  output channels per group. The 2×2 Gemmini model has room for 32 input
  and weight bytes combined and 16 output elements.
- TVM compiles calls outside the supported types, layouts, shapes or
  schedule guards through its normal pipeline. Vendors can import the
  published goal into a new schedule and list the schedule in their
  target manifest.

Run the convolution integration tests from the repository root.

```sh
uv run --locked --project integrations/tvm pytest integrations/tvm/tests/test_conv2d.py
```

## Run on Chipyard

Use the existing `HwisaGemminiDim2Config` Verilator simulator and a RISC-V
bare-metal C++ compiler with `htif.specs`.

```sh
uv run --project integrations/tvm python examples/gemmini/tvm/matmul_relu.py \
  --cc /path/to/riscv64-unknown-elf-g++ \
  --simulator /path/to/simulator-chipyard.harness-HwisaGemminiDim2Config \
  --output build/tvm/matmul_relu.elf
```

The demo shows the Relax partition and selected TISA schedule. The bare-metal
test driver calls the generated TVM packed functions for matmul and ReLU
directly, then compares both outputs to a scalar reference. A successful
simulation prints `TVM Gemmini matmul + ReLU passed`.

## Export for the Relax VM

Use a Linux RV64 cross-compiler to package the full graph and both kernels into
a shared library.

```sh
uv run --project integrations/tvm python examples/gemmini/tvm/matmul_relu.py \
  --cc /path/to/riscv64-unknown-linux-gnu-g++ \
  --output build/tvm/matmul_relu.so
```

On an RV64 Linux system with Gemmini and a compatible native TVM Relax runtime,
run `python examples/gemmini/tvm/matmul_relu.py --run build/tvm/matmul_relu.so`.
That mode runs the exported graph through the Relax VM. Both export commands
accept `--checker` to use a different `tisa-check` binary.

## Run quantized attention

The [attention example](../../examples/gemmini/tvm/attention.py) defines the
four-token causal attention graph in TVM Relax. Run it on the development host
to compare the Relax VM output against the five scalar reference fixtures.

```sh
uv run --locked --project integrations/tvm python -m examples.gemmini.tvm.attention
```

For RV64 Linux with Gemmini, export the same graph with BYOC. TVM compiles
the score matmul, causal masking, softmax, and Q7 rounding. TISA provides
the final `weights × V` matmul.

```sh
uv run --locked --project integrations/tvm python -m examples.gemmini.tvm.attention \
  --cc /path/to/riscv64-unknown-linux-gnu-g++ \
  --output build/tvm/attention.so
```

On the target, with a compatible native TVM Relax runtime, run
`python -m examples.gemmini.tvm.attention --run build/tvm/attention.so`
from the repository root.

To offload both attention matmuls, add
`--package examples/gemmini/tvm/targets/gemmini-wide.toml` to the export
command. This package adds a schedule for the four-column score matmul on
the same Gemmini hardware. The export logs identify the schedules selected
for each package.

The shared [softmax goal](../../examples/goals/softmax_q7.tisa) accepts any
positive row count `R` and row length `N`. For integer logit `x`, its real
value is `x/D`. Each weight must be in `0..127` and within one count of
`127 * softmax(x/D)` on its row. The checker verifies a schedule at its
selected shape and scale using rational bounds on the real exponential.
A proof timeout or insufficient precision yields an inconclusive result.
Run the opt-in attention demo on the host with both matmuls and all four causal
softmax prefixes offloaded to the sample target's portable C++ kernels.

```sh
uv run --locked --project integrations/tvm python -m examples.gemmini.tvm.attention --approximate-softmax
```

TVM slices out the visible prefix and pads masked positions with zeros. The
[sample schedule](../../examples/sample/tvm/softmax.tisa) supports individual
rows of length 1 through 4 at `D=2`. Target packages without an applicable
schedule use TVM softmax. For RV64 library export and execution of this variant,
pass `--approximate-softmax` to both the export and run commands.
