# Generate Torch and TVM accelerator integrations from one pattern

A pattern author describes a computation once using Torch operators. The generator produces a hardware-independent TISA goal and a registration for each requested compiler. A vendor implements the goal with a schedule and provides a way to export and run it. Success means an ordinary Torch model and an independently authored TVM Relax program both call the accelerator with their actual input tensors and return correct results.

## Implemented first version

The implementation is under [tisa_adapter](tisa_adapter/README.md). It generates concrete-shape portable goals and Torch/Relax registrations for integer matmul, convolution, tensor add and ReLU patterns. Both generated adapters run multiple patterns through the same Gemmini vendor and return actual simulator outputs to their frameworks. Host regression tests exercise integer limits, overlap, shared intermediates, attribute guards and fallback. The end-to-end demo checks both independent compiler pipelines on two input sets. The reference vendor uses scalar Gemmini products and RISC-V epilogues. Symbolic signatures and a high-performance tiled vendor implementation remain extensions to this version.

## Proposed author interface

The following is a sketch of the intended API. The initial implementation supports a documented subset of Torch functions, tensor types, attributes, and shapes.

```python
@pattern
def mm(a, b):
    return torch.matmul(a, b)

@pattern
def conv_bias_relu(x, weight, bias):
    y = torch.nn.functional.conv2d(x, weight, bias=None, stride=1, padding=0)
    return torch.relu(torch.add(y, bias))

generate(
    patterns=[mm, conv_bias_relu],
    signatures=[mm_signature, conv_signature],
    compilers=["torch", "tvm"],
    output_dir="generated",
)
```

Each signature declares input ranks, dtypes, named dimensions, and relevant preconditions. For the fused example, define the bias shape as `[1, C_out, 1, 1]` for NCHW output. A bare `[C_out]` in a separate add follows trailing-axis broadcasting and can change the result. Generated registrations take the vendor target when installed in a compiler. The same generated files can therefore be used with different vendor packages.

Keep the shared language, operator mappings, generator, and compiler adapters under `integrations/tisa_adapter/`. Emit one importable goals module and a registration module for each requested compiler. Keep Gemmini instructions, schedules, memory placements, and kernel export in the vendor package. A new combination of supported operators should require just a pattern and signature from the author and a schedule from the vendor.

## Implementation order

| Milestone | Implementation and completion check |
|---|---|
| 1. Pin down the two examples | Pin the Torch and TVM environments. Capture the actual Torch graph and build a native Relax reference for each pattern. Record operator overloads, intermediate dtypes, output dtype, broadcasting and layouts. Run both references on identical inputs, including values that expose narrowing and the order of add and ReLU. Select a concrete integer signature for each example that both stacks execute and that Gemmini can implement. These fixtures define the behavior for later tests. |
| 2. Generate the goal and both matchers | Capture pattern functions as a small, typed graph of inputs, constants, operations and results. For each supported operator, define its Torch spellings, corresponding Relax expression, shape and dtype rules, and translation to a TISA expression. Compose these rules across the graph to emit inspectable `@tisa.portable_goal` Python source and compiler matcher registrations. Generate once for both patterns together. Report unsupported overloads or attributes at generation time. |
| 3. Connect vendor schedules | Register a Gemmini schedule against the same generated goal imported by both adapters. Reuse the existing portable matmul goal when its semantics match exactly. Keep hardware bounds and bank placements in the schedule. Generalize the current matmul-specific export interface to carry ordered input and output buffers, shapes, dtypes, layout requirements and the callable symbol. Prove each selected schedule at the requested shape and run the exported kernel on Chipyard against the reference. |
| 4. Deliver one complete matmul path through both compilers | For TVM, generate a Relax pattern registration and reuse the existing partition, selection and external-call logic. For Torch, implement a `torch.compile` backend that recognizes regions in the captured FX graph, replaces accepted regions with callable accelerator operations, and runs the remaining graph normally. Normalize the graph forms observed in milestone 1. Both adapters ask the same vendor target to select and export a schedule. Run the compiled models with different input values and compare their returned tensors with their original programs. |
| 5. Deliver fusion and multiple registrations | Add the convolution, add and ReLU operator rules and a Gemmini schedule for the exact fused goal. Match the complete region, verify its boundary inputs and outputs, and replace it with one accelerator call. Prefer the largest eligible match, then declaration order for ties. If a larger candidate has no usable schedule, consider smaller registered matches. Preserve any intermediate consumed outside the region by declining a single-output fusion that would remove it. Test both generated registrations active in the same model. |
| 6. Exercise the user workflow | Give the user one generation command and one runnable example per compiler. From a clean generated directory, generate both registrations, load the vendor package, compile the high-level programs, and run the acceptance cases below. Each run reports the matched region, goal, concrete shape, chosen schedule or fallback reason, and accelerator launches. |

**Arithmetic is part of the pattern.** Gemmini's current matmul goal takes signed i8 inputs and produces i32 with wrapping. An ordinary Torch matmul on i8 tensors must follow the result dtype and arithmetic of the captured Torch operation. Implement the matching output conversion in the vendor schedule when required. A source pattern that explicitly widens its inputs can have a separate goal. Likewise, the current Gemmini conv schedule saturates each convolution output to i8. Early saturation can change the result of a later bias add. For the fused schedule, preserve the source graph's intermediate precision and conversion order, adding Gemmini instruction semantics or lowering support where needed. Demonstrate cases near the numeric limits before enabling either mapping. [Portable matmul](../src/tisa/goals/library/matmul.py) · [Gemmini goals](../examples/gemmini/goal.py) · [Existing schedules](../examples/gemmini/schedule.py)

**Goal identity must survive generation.** Have the vendor and both compiler registrations import one canonical contract. Include the typed graph and semantic attributes in its identity or check them when loading a named goal. A changed dtype, bias axis or overflow rule must never select an old schedule solely because the pattern function kept its name. Use the current selector's verification, applicability and cost outcomes. A missing, inapplicable or inconclusive schedule leaves the original region available for normal compilation. [Current goal lookup](../src/tisa/isa.py) · [Schedule selection](../src/tisa/goal_achiever/achiever.py)

## Running the entire model

Use the existing patched Gemmini DIM=2 Chipyard simulator as the first accelerator. For a common test setup, run Torch and the Relax VM on the host. Their generated call wrappers invoke the same vendor launcher. It transfers the **actual arguments of that call** to a RISC-V driver, executes the exported kernel on simulated Gemmini, waits for completion, and copies the result into the framework output. A first implementation can stage inputs in the simulator load image and return output bytes through a machine-readable driver response. The existing Chipyard tooling provides kernel compilation, linking and simulator invocation. Its current fixed test inputs and pass/fail marker need to become a tensor round trip for this path. Keep simulator startup time separate from kernel performance. [Chipyard harness](tvm_gemmini/src/tvm_gemmini/chipyard.py) · [Existing driver](tvm_gemmini/src/tvm_gemmini/native/main.cc)

Run a small matmul through this launcher early in milestone 3. Then invoke it through a Torch graph call and a Relax external call in milestone 4. This makes data transport and framework buffer ownership testable before adding fusion. Use the original framework computation when compile-time checks reject a region. A simulator or kernel failure after dispatch should surface as an execution failure so that an accelerator test cannot silently pass on the CPU. [TVM adapter](tvm_gemmini/src/tvm_gemmini/backend.py) · [PyTorch custom backends](https://docs.pytorch.org/docs/stable/torch.compiler_custom_backends.html) · [PyTorch custom operators](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)

## Acceptance tests

Run every row from both a high-level Torch model and a separately constructed TVM Relax program. Check output shape, dtype and values against the original program. Record the actual accelerator entry and completion for each offloaded call.

| Case | Required observation in each compiler |
|---|---|
| Single matmul | An aligned shape and a supported partial tile both execute a verified Gemmini schedule. Run the compiled model twice with different values and observe different correct outputs. |
| Fused conv + add + ReLU | Exactly one accelerator call consumes the image, weights and broadcast bias. Include negative values and a case where moving narrowing before bias would change the result. |
| Multiple user patterns | Generate once with both declarations. One model invokes both goals and feeds at least one accelerator result into an ordinary framework operation. Compare the final model result and check the two accelerator calls. |
| Overlapping regions | Also register a shorter convolution pattern. Exercise a fused match, an unavailable fused schedule with an eligible shorter match, and an intermediate with a second consumer. Check the chosen regions and all outputs. |
| Fallback | An unsupported shape, a mismatched attribute, and a supported pattern with no vendor schedule each run correctly through the original framework path. Confirm zero accelerator launches for the declined region. |
| Vendor independence | Both compilers consume the same goals module and Gemmini package. Supplying a previously missing schedule enables its registered pattern in both compilers without editing either adapter. |

The first release is complete when these runs pass with the generated registrations and actual Gemmini execution. XLA can later consume the same pattern graph, contracts and vendor package through an additional compiler adapter.
