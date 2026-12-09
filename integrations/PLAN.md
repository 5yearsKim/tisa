# Generate Torch and TVM accelerator integrations from one pattern

A pattern author describes a computation once using the Torch-style operators in `tisa_adapter.ops`. The generator produces a hardware-independent TISA goal and a registration for each requested compiler. A vendor implements the goal with a schedule and provides a way to export and run it.

## Implemented first version

The implementation is under [tisa_adapter](tisa_adapter/README.md). It generates concrete-shape portable goals and Torch/Relax registrations for integer matmul, convolution, tensor add and ReLU patterns. Host regression tests exercise both compiler adapters, including integer limits, overlap, shared intermediates, attribute guards and fallback. The demo generates portable goals and an adapter for the selected compiler, then writes a compiled model with external calls and their tensor signatures. The vendor supplies those calls and runs the model.

## Author interface

```python
from tisa_adapter import GraphPattern, TensorGraph, generate_bundle
from tisa_adapter import ops

def conv_bias_relu(x, weight, bias):
    return ops.nn.relu(ops.add(ops.nn.conv2d(x, weight), bias))

generate_bundle(
    [
        TensorGraph(GraphPattern("mm", ops.matmul, mm_signature)),
        TensorGraph(GraphPattern("conv_bias_relu", conv_bias_relu, conv_signature)),
    ],
    compilers=["torch", "tvm"],
    output_dir="generated",
)
```

Each signature declares input ranks, dtypes, named dimensions, and relevant preconditions. For the fused example, define the bias shape as `[1, C_out, 1, 1]` for NCHW output. A bare `[C_out]` in a separate add follows trailing-axis broadcasting and can change the result. Generated registrations take the vendor target when installed in a compiler. The same generated files can therefore be used with different vendor packages.

Keep the shared language, operator mappings, generator, and compiler adapters under `integrations/tisa_adapter/`. Emit one importable goals module and a registration module for each requested compiler. A hardware-neutral reference schedule checks the compiler integration. Vendors supply device instructions, memory placements, and executable kernels.

## Implementation order

| Milestone | Implementation and completion check |
|---|---|
| 1. Pin down the two examples | Pin the Torch and TVM environments. Capture the actual Torch graph and build a native Relax reference for each pattern. Record operator overloads, intermediate dtypes, output dtype, broadcasting and layouts. Run both references on identical inputs, including values that expose narrowing and the order of add and ReLU. Select a concrete integer signature that both stacks support. |
| 2. Generate the goal and both matchers | Capture pattern functions as a small, typed graph of inputs, constants, operations and results. For each supported operator, define its Torch spellings, corresponding Relax expression, shape and dtype rules, and translation to a TISA expression. Compose these rules across the graph to emit inspectable `@tisa.portable_goal` Python source and compiler matcher registrations. Generate once for both patterns together. Report unsupported overloads or attributes at generation time. |
| 3. Connect schedules | Prove each reference schedule against the same generated goal imported by both adapters. Record the external symbol with its ordered inputs and output shapes and dtypes. |
| 4. Deliver one complete matmul path through both compilers | Generate a Relax pattern registration and a Torch backend that replace supported regions with accelerator calls. Use the same verified schedule for both compilers and check the rewrites with a host reference implementation. |
| 5. Deliver fusion and multiple registrations | Add the convolution, add and ReLU operator rules and verify the schedule for the full fused goal. Match the complete region, verify its boundary inputs and outputs, and replace it with one accelerator call. Prefer the largest eligible match, then declaration order for ties. If a larger candidate has no usable schedule, consider smaller registered matches. Preserve any intermediate consumed outside the region by declining a single-output fusion that would remove it. Test both generated registrations active in the same model. |
| 6. Exercise the user workflow | From a clean work directory, generate goals and an adapter, then compile the model. Check that the native host artifact and its manifest contain each expected accelerator call. |

**Arithmetic is part of the pattern.** Preserve the result dtype, intermediate precision, and conversion order of the source graph. For example, narrowing the convolution output before adding bias can change the result. Exercise those cases near the numeric limits in the host tests.

**Goal identity must survive generation.** Have the vendor and both compiler registrations import one canonical contract. Include the typed graph and semantic attributes in its identity or check them when loading a named goal. A changed dtype, bias axis or overflow rule must never select an old schedule solely because the pattern function kept its name. Use the current selector's verification, applicability and cost outcomes. A missing, inapplicable or inconclusive schedule leaves the original region available for normal compilation. [Current goal lookup](../src/tisa/isa.py) · [Schedule selection](../src/tisa/goal_achiever/achiever.py)

## Acceptance tests

Exercise each case in Torch and TVM Relax. Use a reference implementation to compare output shapes, dtypes and values against the original program. Make sure schedule-only compilation preserves each expected external call.

| Case | Required observation in each compiler |
|---|---|
| Single matmul | Both the default shape and a supported partial shape select a verified schedule. Check the result against the original framework computation. |
| Fused conv + add + ReLU | Exactly one accelerator call consumes the image, weights and broadcast bias. Include negative values and a case where moving narrowing before bias would change the result. |
| Multiple user patterns | Generate once with both declarations. One model invokes both goals and feeds at least one accelerator result into an ordinary framework operation. Compare the final model result and check the two accelerator calls. |
| Overlapping regions | Also register a shorter convolution pattern. Exercise a fused match, an unavailable fused schedule with an eligible shorter match, and an intermediate with a second consumer. Check the chosen regions and all outputs. |
| Fallback | An unsupported shape, a mismatched attribute, and a supported pattern with no vendor schedule each run correctly through the original framework path. Confirm zero accelerator launches for the declined region. |
| Vendor independence | Both compilers consume the same goals module and schedule provider. Supplying a previously missing schedule enables its registered pattern in both compilers without editing either adapter. |
