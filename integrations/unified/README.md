# Generate Torch and TVM integrations

Define a pattern with Torch functions, supply an explicit tensor signature, and generate a portable TISA goal plus Torch and TVM registrations. Both registrations accept the same vendor object. The included Gemmini vendor runs the exported kernel on the existing Chipyard simulator and returns its output to the running framework.

## Define and generate

```python
import torch
from tisa_integrations import TensorSpec, generate, load_module, pattern

@pattern
def mm(a, b):
    return torch.matmul(a, b)

@pattern
def conv_bias_relu(x, weight, bias):
    c = torch.nn.functional.conv2d(x, weight, bias=None, stride=1, padding=0)
    return torch.relu(torch.add(c, bias))

generate(
    patterns=[mm, conv_bias_relu],
    signatures=[
        dict(a=TensorSpec((2, 2)), b=TensorSpec((2, 2))),
        dict(x=TensorSpec((1, 1, 3, 3)),
             weight=TensorSpec((1, 1, 2, 2)),
             bias=TensorSpec((1, 1, 1, 1))),
    ],
    compilers=["torch", "tvm"],
    output_dir="build/generated",
)
```

The generated directory contains `patterns.json`, `goals.py`, `torch_adapter.py`, and `tvm_adapter.py`. Goals have concrete shapes and preserve the dtype of each intermediate, including integer wrapping. Their identities include the typed graph and attributes. Regenerate for another signature.

For patterns authored with `tisa_integrations.ops`, construct concrete `TensorGraph` objects and pass them to `generate_bundle(graphs, compilers=["torch", "tvm"], output_dir="build/generated")`. `TorchAdapter.generate(graphs, path=...)` and `TVMAdapter.generate(graphs, path=...)` can also write an adapter module next to the portable `goals.py` for those same graphs.

```python
backend = load_module("build/generated/torch_adapter.py").install(vendor)
compiled_model = torch.compile(model, backend=backend, fullgraph=True)
result = compiled_model(*torch_inputs)

partition = load_module("build/generated/tvm_adapter.py").install(vendor)
partitioned = partition(relax_module)
executable = relax.build(partitioned, target="llvm")
vm = relax.VirtualMachine(executable, tvm.cpu())
result = vm["main"](*tvm_inputs)
```

Import `tvm` and `from tvm import relax` for the second example. `relax_module` can be authored independently of the Torch model. The generated matcher maps the pattern into Relax operators. The Torch matcher operates on the FX graph received by a custom `torch.compile` backend. Both use a synchronous call boundary, copy noncontiguous inputs into compact host buffers, and validate returned shapes and dtypes. Read `backend.bundle.report` or `partition.bundle.report` for matched contracts, vendor schedule names and selection failures.

## Run on Gemmini

From the repository root, use the checked-in environment lock and your RISC-V toolchain. The following paths match the existing simulator artifacts in this workspace. The compiler path is supplied by the caller.

```sh
uv run --project integrations/unified --locked --python 3.11 tisa-integrations \
  --compiler /path/to/riscv64-unknown-elf-gcc \
  --sdk build/gemmini-calibration/chipyard/generators/gemmini/software/gemmini-rocc-tests \
  --params build/gemmini-calibration/include/gemmini_params.h \
  --simulator build/gemmini-calibration/chipyard/sims/verilator/simulator-chipyard.harness-HwisaGemminiDim2Config-debug \
  --output build/unified
```

The demo generates both patterns, compiles a Torch model and a separately authored Relax model, and invokes each twice with different inputs. Both models combine the two accelerator results using ordinary framework operations. It checks the final outputs against eager Torch and requires eight successful simulator executions. Missing files, build errors, simulator failures and malformed results surface as errors.

The driver embeds each call's actual tensor values into a temporary RISC-V executable. It prints output elements between explicit markers, and the launcher returns them to Torch or TVM. Concurrent invocations have separate driver and ELF paths. Compilation and simulator startup add substantial overhead.

This reference Gemmini lowering uses the existing verified 1×1 matmul for each product, with addition, narrowing and ReLU in the RISC-V host code inside the delegated kernel. Each complete matched region has one framework call and one simulator run. The implementation deliberately uses small kernels to validate correctness and data transport. Kernel performance requires a vendor schedule that tiles and fuses work efficiently.

## Add a vendor

Implement `prepare(record, goal)`. It receives the typed pattern graph and canonical portable `GoalDefinition`. Return `None` when unsupported, or return a `tisa_integrations.runtime.Kernel` containing a schedule implementing that goal and a synchronous `run(arrays)` callback. The callback receives ordered, compact NumPy input buffers and must return one NumPy output with the declared shape and dtype.

The shared runtime verifies the schedule before enabling its call. A wrong contract or invalid schedule raises an error. An inapplicable or inconclusive schedule uses framework fallback. Verification covers every valid input at the generated shape under the vendor instruction semantics. The C lowering and device conformance are also exercised by execution tests.

See [the Gemmini vendor](src/tisa_integrations/gemmini.py) for an implementation. Its composite ISA describes the scalar host operations and Gemmini product calls used by the executable. It generates one candidate schedule per contract and supplies a synchronous launcher. The compiler registrations have no Gemmini dependencies.

## Supported patterns and fallback

The first version supports pure, single-output DAGs built from rank-two `torch.matmul`, rank-four NCHW/OIHW `torch.nn.functional.conv2d`, tensor `torch.add` (also `+`), and `torch.relu`. Convolution supports no built-in bias, unit stride and dilation, zero padding and one group. Express bias as a separate broadcast add. Signatures have fixed positive shapes and signed `int8` or `int32` dtypes. The reference Gemmini vendor supports patterns containing matmul or convolution with `int8` tensors up to 64 elements per tensor. Choose another signature or vendor implementation to extend those limits.

Compiler matching checks types, shapes and semantic attributes. Unmatched operators and missing vendor schedules use the original framework path. Larger patterns have priority. A shared intermediate prevents replacing a region that would remove an observable value. If an unavailable larger pattern contains a registered shorter one, that shorter pattern can still be delegated. Add new combinations of supported operators through pattern declarations. Additional Torch spellings, operators and attributes require extending the shared operator rules and their compiler mappings.

## Tests

```sh
uv run --project integrations/unified --locked --python 3.11 --group dev \
  python -m pytest -q integrations/unified/tests
```

Host tests verify generated schedules against their goals, then exercise both compiler adapters with a reference vendor. They include integer overflow, multiple registrations, partial shapes, missing schedules, overlapping patterns and shared intermediates. The Gemmini demo above separately checks real accelerator execution. [Implementation plan](../PLAN.md)
