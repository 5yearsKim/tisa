# TISA project intent

TISA aims to let a hardware vendor describe an ML accelerator once and reuse its
kernel implementations across ML compilers and optimization toolkits. Today,
bringing an accelerator to another compiler often means writing another custom
integration. TISA's intended design gives compilers a shared way to request a
computation by contract. Vendors supply ways to execute that computation on their
hardware.

## Contracts and schedules

A **contract** specifies what a kernel must compute for all valid values of its
symbolic dimensions. It defines its inputs, outputs, types, and required
numerical behavior independently of the compiler or ISA. Two compilers can
request the same contract, and two accelerators can implement it. A contract can
relate several outputs to each other and to the original inputs. The contract
can also allow several correct results. For example, an argmax contract can accept
either index when two elements share the maximum. A compiler that requires the
first index needs that tie rule in its contract.
For example, an integer matmul contract can require signed 8-bit inputs and a
signed 32-bit result with specified overflow behavior. Those details determine
whether the contract matches an operation in a compiler's graph.

A **schedule** implements a contract using a particular ISA. It chooses how to
place data, tile the computation, move values between memories, and order
instructions. A contract can have several schedules on the same accelerator. Each
schedule can declare the conditions under which it applies, such as a tile
size or a shape constraint.

## Who provides what

- **TISA** provides the language, compiler adapters, and machinery to verify,
  compare, select, and export schedules.
- **The hardware vendor** describes the accelerator's state, instruction
  semantics, and performance characteristics. The target also needs an
  executable lowering path and a calling convention so a compiler can invoke
  the selected kernel. The vendor can supply schedules directly or use search
  to generate candidates against the same specification.
- **A compiler adapter** maps supported operations or graph regions to one or
  more TISA contracts. It supplies the shapes, types, and other constraints of the
  call, then integrates the resulting kernels into the compiled program.

## From a compiler request to a runnable kernel

For example, a TISA adapter for TVM could use TVM's Bring Your Own Codegen
(BYOC) interface to recognize a matmul region and request the matching contract
for its shape and target. One candidate schedule might keep weights on the
accelerator across output tiles. Another might keep activations in local
memory. Both implement the same numerical contract.

TISA should determine which candidates apply to the request and verify each
eligible schedule against the contract using the vendor's instruction semantics.
For a requested shape, verification should establish the required result for
every input allowed by the contract. Among the verified candidates, the
compiler should be able to select the best implementation for its objective,
such as the lowest estimated cycle count under the target's performance model.
The selected schedule should lower to a runnable kernel binary that the
adapter can link or load and call.

This workflow gives AI a concrete search problem. It can vary tiling, placement,
and instruction order, check each candidate against a fixed contract, and compare
performance on the same target. A verified candidate discovered through one
compiler becomes available to every adapter that requests the same contract under
compatible conditions.

## Requirements for use across compilers and accelerators

A vendor should be able to add a target through its vendor package while
existing compiler adapters continue to work. Likewise, a new compiler adapter
should be able to use existing vendor packages. Both teams should be able to
test their implementations independently against the same contracts.

1. **Portable contract identity.** An adapter and a vendor package should be able
   to reference the same contract by its qualified name independently of the target ISA. A
   matmul contract can cover `A[M, K] × B[K, N] → C[M, N]` for all positive
   `M`, `K`, and `N` while specifying element types, accumulation width, and
   overflow behavior. A requirement such as “`K` is a multiple of 16” belongs
   to the schedule that needs it. The same registration mechanism should
   support standard, vendor-defined, and fused contracts.

2. **Discoverable schedule capabilities.** An adapter should be able to query
   candidate schedules by contract and target and inspect their shape, layout,
   alignment, workspace, and ISA feature requirements. If a dimension is
   known only at runtime, the adapter should be able to guard the kernel call.
   An empty candidate set or a failed guard should let the compiler take its
   fallback path.

3. **A callable kernel contract.** A vendor package should specify how to
   lower, link or load, and launch a kernel on its target. Each exported
   artifact should identify its entry point and calling convention, accepted
   buffer layouts and memory spaces, aliasing rules, and required workspace.
   For asynchronous execution, the contract should tell the caller how to
   observe completion and when it may read outputs or reuse buffers.

4. **Scoped verification and target conformance.** A verification result
   should identify the contract, schedule, ISA semantics, assumptions, and shapes
   covered. A failed proof should report a counterexample when one is found,
   and a solver timeout should be reported as inconclusive. Vendors should
   also be able to run exported kernels against reference results on a
   simulator or device. Those tests exercise the encoding, layout, and launch
   path used by the deployed kernel.

5. **Workload-aware selection.** The selection request should carry the
   objective and resource limits. For example, a compiler could request the
   lowest latency with at most 64 KiB of workspace. TISA should rank eligible,
   verified schedules using the target's performance model and allow target
   measurements to refine the ranking. When an adapter compares offload with
   its fallback, it should account for transfers and layout conversions.
   Handwritten and AI-generated schedules should use the same verification
   and ranking interface.

6. **Compatibility and reproducibility.** Each portable contract name identifies one contract.
   Changing its meaning requires a distinct name. ISA semantics, hardware
   performance profiles, and the kernel ABI should have independent versions.
   Binaries, proof results, and measurements should record the contract name,
   dependency versions, and build or run conditions. Revising a DMA
   latency estimate should trigger re-ranking. Changing what a DMA instruction
   reads or writes should also trigger re-verification of affected schedules.

## First adoption milestone

Exercise one shared integer matmul contract through two compiler adapters on both
the sample ISA and Gemmini. Give Gemmini at least two schedules with different
applicability or cost. Through each adapter, request a tile-aligned shape, an
odd shape that requires partial tiles, and a shape that exceeds target capacity.
For supported cases, check the selected schedule, its verification result,
and the output of the exported kernel. For unsupported cases, check that the
compiler executes its fallback and produces the expected result. The second
adapter should pass these checks using the same vendor packages as the first.

## Development loop

1. Choose a milestone that serves a compiler or vendor workflow. Write down
   the end-to-end behavior that will demonstrate it.
2. Implement the smallest complete path through the relevant interfaces. Use
   an existing target and adapter to exercise it before extending the design.
3. Test a supported case, a boundary case, and an unsupported case. Check
   numerical conformance on the target simulator or device when the change
   affects executable lowering.
4. Review contract semantics, schedule applicability, failure outcomes, and
   compatibility against the requirements above. Record any parts of the
   milestone that still need verification and use them to plan the next pass.

[TISA Adapter](../tisa_adapter/README.md) compiles Torch and TVM models with
external calls backed by portable contracts. The [TVM/Gemmini lab](../labs/tvm_gemmini/README.md)
reuses the Gemmini target and links the selected kernel into the Chipyard
test. It checks aligned and partial tiles against a scalar reference on
Chipyard and an out-of-range workload through TVM's CPU fallback.
