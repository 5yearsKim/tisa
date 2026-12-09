# Generate Torch and TVM integrations

Define a pattern with `tisa_adapter.ops`, supply an explicit tensor signature, and generate a portable TISA goal plus Torch and TVM registrations. Both registrations accept the same goal-to-kernel function. The demo compiles a model with external calls to the accelerator implementation.

## Define and generate

```python
from tisa_adapter import GraphPattern, TensorGraph, TensorSpec, generate_bundle
from tisa_adapter import ops

def conv_bias_relu(x, weight, bias):
    return ops.nn.relu(ops.add(ops.nn.conv2d(x, weight), bias))

patterns = [
    GraphPattern("mm", ops.matmul, {"a": TensorSpec((2, 2)), "b": TensorSpec((2, 2))}),
    GraphPattern(
        "conv_bias_relu",
        conv_bias_relu,
        {
            "x": TensorSpec((1, 1, 3, 3)),
            "weight": TensorSpec((1, 1, 2, 2)),
            "bias": TensorSpec((1, 1, 1, 1)),
        },
    ),
]
generate_bundle(
    [TensorGraph(pattern) for pattern in patterns],
    compilers=["torch", "tvm"],
    output_dir="build/generated",
)
```

The generated directory contains `patterns.json`, `goals.py`, `torch_adapter.py`, and `tvm_adapter.py`. Goals have concrete shapes and preserve the dtype of each intermediate, including integer wrapping. Their identities include the typed graph and attributes. Regenerate for another signature.

Use `generate_portable_goals(graphs, path=...)` to write the goals separately. `TorchAdapter.generate(graphs, path=..., goals=...)` and `TVMAdapter.generate(graphs, path=..., goals=...)` accept the loaded goals module and check its contracts before writing the adapter.

```python
import torch
import tvm
from tisa_adapter import load_module
from tvm import relax

backend = load_module("build/generated/torch_adapter.py").install(implementation)
compiled_model = torch.compile(model, backend=backend, fullgraph=True)
result = compiled_model(*torch_inputs)

partition = load_module("build/generated/tvm_adapter.py").install(implementation)
partitioned = partition(relax_module)
executable = relax.build(partitioned, target="llvm")
vm = relax.VirtualMachine(executable, tvm.cpu())
result = vm["main"](*tvm_inputs)
```

Build `relax_module` with native Relax operators. The generated TVM matcher maps the pattern into Relax operators. The Torch matcher operates on the FX graph received by a custom `torch.compile` backend. Both use a synchronous call boundary, copy noncontiguous inputs into compact host buffers, and validate returned shapes and dtypes. Read `backend.bundle.report` or `partition.bundle.report` for matched contracts, selected schedules and selection failures.

## Compile the demo

Run these three commands from the repository root. Use `torch` or `tvm` for the compiler in both of the last two commands. All three commands share `build/tisa_adapter` by default. Pass `--work-dir` to each command to use a different directory.

```sh
uv run --project integrations/tisa_adapter --locked --python 3.11 \
  python -m integrations.tisa_adapter.examples.generate_goal

uv run --project integrations/tisa_adapter --locked --python 3.11 \
  python -m integrations.tisa_adapter.examples.generate_adapter --compiler tvm

uv run --project integrations/tisa_adapter --locked --python 3.11 \
  python -m integrations.tisa_adapter.examples.compile_model --compiler tvm
```

`generate_goal` writes `goals.py` for both patterns. `generate_adapter` checks those goals and writes `torch_adapter.py` or `tvm_adapter.py`. `compile_model` uses hardware-neutral reference schedules, checks that both patterns become external calls, and writes the native host artifact under `build/tisa_adapter/compiled/<compiler>/`.

| Compiler | Model artifact | Inspection file |
| --- | --- | --- |
| TVM | `model.so`, a Relax VM library | `model.relax.py` |
| Torch | `model.pt2`, an AOTInductor package | `model.fx.py` |

`externals.json` lists the exact names, argument order, shapes, and dtypes the vendor must implement. For TVM, provide a packed function for each `tisa.*` symbol. It takes the inputs followed by the output tensor and writes into that output. For Torch, register a custom operator for each `tisa::*` symbol. It takes the inputs and returns the output tensor. The vendor registers those functions before loading and executing the model. The demo ends after writing the artifacts.

## Supply an accelerator implementation

Pass a function to `install()`. The function receives a portable `GoalDefinition` and returns a `Kernel` for any goal it can execute. For an accelerator with an existing schedule and launcher, the entire implementation can be a lookup.

```python
from tisa_adapter import Kernel

kernels = {matmul_schedule.goal.name: Kernel(schedule=matmul_schedule, run=launch_matmul)}

def implementation(goal):
    return kernels.get(goal.name)
```

`launch_matmul(arrays)` receives ordered, contiguous NumPy input tensors and returns the output with the goal's declared shape and dtype. Use `Kernel(schedule=matmul_schedule)` to emit an external call for the vendor to bind later. Return `None` from `implementation` for goals the accelerator does not support.

The shared runtime verifies the schedule before enabling its call. A wrong contract or invalid schedule raises an error. An inapplicable or inconclusive schedule uses framework fallback. Verification covers every valid input at the generated shape under the vendor instruction semantics.

The demo uses [`create_reference_implementation(graphs, work_dir=...)`](examples/reference_schedule.py) to check compilation for any supported concrete pattern. It expresses the graph as one abstract instruction with input and output banks sized and typed from the graph. The saved schedules describe tensor semantics for verification. Vendors supply their own schedules and external kernels for deployment.

## Supported patterns and fallback

Patterns support pure, single-output DAGs built from `ops.matmul`, `ops.nn.conv2d`, `ops.add`, and `ops.nn.relu`. Matmul accepts matrices and batched matrices with per-batch or shared weights. Convolution uses NCHW inputs, OIHW weights, unit stride and dilation, zero padding, and one group. Express bias as a separate broadcast add. Compiler registrations and the reference schedules require fixed positive shapes and signed `int8` or `int32` dtypes.

Compiler matching checks types, shapes and semantic attributes. Unmatched operators and missing vendor schedules use the original framework path. Larger patterns have priority. A shared intermediate prevents replacing a region that would remove an observable value. If an unavailable larger pattern contains a registered shorter one, that shorter pattern can still be delegated. Add new combinations of supported operators through pattern declarations. Additional Torch spellings, operators and attributes require extending the shared operator rules and their compiler mappings.

## Tests

```sh
uv run --project integrations/tisa_adapter --locked --python 3.11 --group dev \
  python -m pytest -q integrations/tisa_adapter/tests
```

Host tests verify generated schedules against their goals, then exercise both compiler adapters with a reference implementation. They include integer overflow, multiple registrations, partial shapes, missing schedules, overlapping patterns and shared intermediates. [Implementation plan](../PLAN.md)
