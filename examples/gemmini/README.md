# Gemmini examples

These examples model a DIM=2 integer Gemmini, verify and schedule matmul
kernels, and benchmark complete attention and ResNet blocks on Chipyard.

| Directory | What it contains |
| --- | --- |
| [isa/](isa/) | [ISA entry point](isa/instructions.tisa), shared state, and instruction definitions. |
| [hardware/](hardware/) | Hardware profile and matching Chipyard configuration. |
| [schedules/matmul/](schedules/matmul/) | Matmul goal and candidate schedules. |
| [schedules/matmul_add/](schedules/matmul_add/) | Fused matmul-add goal, candidate schedules, and the product-only baseline. |
| [layers/](layers/) | Attention and ResNet graphs, scalar reference, and callable C kernels. |
| [benchmarks/](benchmarks/) | Host runners, bare-metal benchmark programs, and shared Chipyard helpers. |
| [docs/](docs/) | [ISA reference](docs/isa.md) and [scheduling report](docs/scheduling-report.md). |

Run the commands below from the repository root. If you have an index
from the former flat layout, rebuild it with the new module paths.

## Build and benchmark with Chipyard

The checked-in [Chipyard configuration](hardware/HwisaGemminiDim2Config.scala) matches
the profile's 2×2 signed array, 16 scratchpad rows and 8 accumulator rows.
The [reported benchmarks](docs/scheduling-report.md) used a locally patched
Gemmini revision `b82d49cc`. With stock RTL, the 2×2 configuration can hit an
accumulator assertion during matmul.

```sh
chipyard=$(realpath ../chipyard)
cp examples/gemmini/hardware/HwisaGemminiDim2Config.scala \
  "$chipyard/generators/chipyard/src/main/scala/config/"
(cd "$chipyard" && source env.sh && make -C sims/verilator CONFIG=HwisaGemminiDim2Config)
```

With the Chipyard RISC-V toolchain on PATH, run:

```sh
bazel build //:tisa-check
python3 -m examples.gemmini.benchmarks.matmul
```

The benchmark verifies and exports all eligible candidates, compares eight
calls to a scalar reference, and checks both sides of the output buffer.
The CSV includes Rocket's `rdcycle` count from before the call to after the
final fence and return. The benchmark reports the median of the seven warm
calls. See the
[scheduling report](docs/scheduling-report.md) for measured results.

## Select and export a matmul schedule

The [shared goal](../goals/matmul.tisa) defines dense signed i8 × i8 → i32 matmul
and minimizes estimated cycles. The four candidates below accept
`1 <= M <= 4`, `1 <= K <= 4`, and `N == 2` on
[hardware.tisa](hardware/hardware.tisa). They include a looper
schedule that tiles M, a grouped looper schedule for short reductions, a
grouped schedule that splits the reduction, and a primitive schedule that
loads each weight tile once and reuses it across output rows.

```sh
bazel build //:tisa-check
bazel-bin/tisa-check --index /tmp/gemmini-schedules.json --select matmul \
  --shape M=4,K=2,N=2 --emit-gemmini-asm \
  examples/gemmini/schedules/matmul/matmul_{schedule,grouped,slab,split_k}.tisa > kernel.S
```

Selection uses the hardware profile and the schedule's concrete operands.
TISA models command issue, DMA requests, local memory accesses, and padded
tile MACs. It expands `loop_ws` into load, execute, and store operations.
The load, execute, and store queues can overlap. Row dependencies make a
consumer wait for its producer and protect a value from early overwrite.

The built-in profile assumes an ideal DRAM responder on the 128-bit DMA
interface. Set DRAM latency and bandwidth in the profile to describe your
memory system. The estimate omits host overhead, queue backpressure, and
shared-bus and memory-bank contention. Chipyard is optional for matmul
schedule selection.

The report includes logical host traffic and peak live local memory at
row granularity. Add `--cost-breakdown` to the selection command or to a
single-schedule check to show each command's predicted issue, start, and
finish cycles. A loop launch spans the internal work it triggers.

Selection exhaustively scores the eligible, verified candidates in the
package. It uses the lowest predicted cycle count and a stable tie break.
The selection report goes to stderr and the callable RV64 assembly goes to
stdout. To inspect one candidate's cost breakdown or export it directly,
pass its TISA file with `--shape` and optionally `--emit-gemmini-asm`.
The [primitive schedule](schedules/matmul/matmul_schedule.tisa) covers the
entire goal shape range.

The generated function takes two dense i8 inputs and one dense i32 output
in goal declaration order. It checks for null and overlapping buffers,
requires C to be 4-byte aligned, and fences before returning. The exporter
unrolls schedule loops. Each `loop_ws` remains one Gemmini launch.
`address(A, byte_offset)` uses a byte offset from the caller's buffer.

## Select and benchmark fused matmul-add

The [matmul-add goal](schedules/matmul_add/matmul_add_goal.tisa) computes `C = A × B + D` with
signed i8 inputs, an i32 addend, and wrapping i32 output. It supports
`1 <= M <= 2`, `1 <= K <= 4`, and `N == 4`. Three schedules either seed
the accumulator with D, use the looper's bias input for a single K tile,
or add D to the finished product in the accumulator before storing C.

```sh
bazel-bin/tisa-check --index /tmp/gemmini-add-schedules.json --select matmul_add \
  --shape M=2,K=3,N=4 --emit-gemmini-asm \
  examples/gemmini/schedules/matmul_add/matmul_add_{seeded,looper,post}.tisa > kernel-add.S
python3 -m examples.gemmini.benchmarks.matmul --matmul-add
```

The exported function is
`void tisa_matmul_add(const int8_t *a, const int8_t *b, int32_t *c, const int32_t *d)`.
All four buffers are dense and disjoint. C and D must be 4-byte aligned.
The benchmark also measures an unfused baseline that stores the Gemmini
product to memory and adds D on the CPU. That baseline is printed
separately from the selectable accelerator schedules.

## Schedule attention and a ResNet block

[goals.json](layers/goals.json) defines two typed graphs and their
candidate schedules. Each graph defines the input tensors, operations, and
output independently of tiling. The scalar evaluator checks the complete
layer. Each accelerator call is a matmul selected and verified by
`tisa-check` against [hardware.tisa](hardware/hardware.tisa).
The runner uses C lowering templates for these two graph shapes.

- **Attention** takes Q, K, and V for one causal head with four tokens.
  It scales logits by 0.5 and runs softmax on the CPU. It rounds each
  probability to the nearest multiple of 1/127 before the second matmul.
  The i32 result is in units of 1/127. Schedules vary the score-row batch
  size and can skip wholly masked tiles or trim masked rows from a tile.
- **ResNet** runs an identity-skip block with two zero-padded 3×3
  convolutions on a 4×4 input with two channels. It truncates the i32
  convolution sums after division by 8. The first convolution applies
  clipped ReLU. The second adds the input before clipped ReLU. The
  schedules lower the convolutions to Gemmini matmul and vary how they
  pack im2col, how many pixels they process, and how they split the
  reduction. A gather schedule replaces runtime index arithmetic with a
  table shared by both convolutions.

```sh
bazel build //:tisa-check
python3 -m examples.gemmini.benchmarks.layers --layer both --output build/layers
```

The runner checks five inputs against the scalar graph on Chipyard, then
selects the lowest median warm cycle count for the whole layer. Use
`--workspace-limit BYTES` to cap scratch arrays. The output directory
contains the winning ELF, the kernel assembly, the C plan header, and the
measurements. The callable functions are `tisa_attention(q, k, v, output)`
and `tisa_resnet_block(x, w1, w2, output)` in
[kernels.c](layers/kernels.c). Callers supply dense, disjoint buffers.

`kernel_cycles_estimate` is the sum of the TISA estimates of the Gemmini
calls. Whole-layer measurements also include CPU work and transfers.
`gemmini_payload_bytes` counts the logical inputs and outputs of the
Gemmini calls. It is independent of burst size and cache-line traffic.
Scratch bytes count tensor arrays and temporary packing buffers. The
gather index table is reported separately as read-only metadata.
