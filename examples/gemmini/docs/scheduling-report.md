# Gemmini matmul scheduling report

The predictions and accuracy figures in this report used the earlier
benchmark-fitted model. The current [Gemmini profile](../hardware/hardware.tisa)
derives estimates from modeled hardware resources.

The original `M=2,K=4,N=2` kernel hit an accumulator assertion in the
matching DIM=2 Chipyard RTL. The default schedule now stages tiles with
primitive commands, reuses each B tile across output rows, and produces
correct full-width i32 results. The package also offers row slabs, grouped
rows, and grouped split-K schedules. The index verifies each eligible
candidate and can export the one with the lowest predicted cycle count.

The [Chipyard configuration](../hardware/HwisaGemminiDim2Config.scala) matches the
integer array and memory sizes in [hardware.tisa](../hardware/hardware.tisa).
All measurements below used Gemmini revision `b82d49cc` with local fixes for
short rows, final-row padding when loading B, and accumulator write timing.
The benchmark patch is available in this repository's history at commit `978351f`.
Fused multi-tile reductions can still reach an accumulator hazard
on this revision. The exporter rejects them and checks that each launch
supplies all five setup commands for its own loop slot.

The benchmark verified 32 candidate and shape combinations across all 16
supported shapes. Each kernel ran eight times on Chipyard Verilator with
different signed inputs. A scalar reference and output guards checked
correctness. Cycle counts use Rocket's `rdcycle` around the entire call,
including the return fence. The table shows the median of the seven warm calls.

| M × K × N | Selected schedule | Predicted | Measured | Other measured schedules |
|---|---|---:|---:|---|
| 2 × 4 × 2 | Weight reuse | 187 | 184 | |
| 4 × 2 × 2 | Weight reuse | 172 | 174 | Grouped 193, row slabs 199 |
| 3 × 4 × 2 | Grouped split-K | 209 | 211 | Weight reuse 219 |
| 4 × 4 × 2 | Grouped split-K | 211 | 214 | Weight reuse 220 |

The cost model accounts for DMA rows, looper startup, and dependent
accumulator updates. Fitting its coefficients on even M and holding out
odd M reduced mean absolute percentage error from **6.1%** with a fitted
RoCC command-count model (`137.21 + 3.85 × commands`) to **2.6%** across 16
held-out measurements. The lowest prediction matched the
fastest measured candidate for every supported shape. These results cover
the four supplied schedules, warm calls, and Chipyard's default simulated
memory. The [README](../README.md#build-and-benchmark-with-chipyard) gives the
build and replay commands.

## Fused matmul-add

The new goal computes `C = A × B + D` with a separate i32 input and wrapping
i32 arithmetic. It covers one or two output rows, four output columns, and
one to four reduction elements. The exporter binds D as the fourth argument,
checks its DMA range, and keeps the original three-argument matmul ABI.

Chipyard Verilator checked 20 accelerator schedule and shape combinations,
plus eight runs of the unfused CPU-add baseline. Each kernel ran eight
times. The benchmark includes positive and negative D values near the i32
limits, verifies that D stays unchanged, and guards both sides of C.
For `K=3`, the partial second reduction tile must contribute without adding
D a second time. The looper schedule uses one K tile per launch.

| M × K × N | Seed accumulator | Looper bias | Add after compute | Gemmini then CPU add |
|---|---:|---:|---:|---:|
| 2 × 2 × 4 | **199** | 215 | 221 | 262 |
| 2 × 3 × 4 | **248** | | 270 | 303 |

Values are median warm cycles for the whole call. The CPU baseline includes
its separate addition and is outside the accelerator selector. Seeding
reuses A across output columns and lets the DMA that loads D run ahead of
computation. The post-add DMA has to wait for the completed product before
it can update the accumulator, which delays the final stores.

The new costs cover looper bias startup and the dependency on the
accumulating DMA. Fitting those terms on even K reduced mean absolute
percentage error from **9.5% to 1.7%** over ten held-out odd-K
measurements. The selector picked the fastest measured accelerator schedule
for all eight shapes. With the previous costs, the chosen schedule took
20.5 extra cycles on average. Run
`python3 -m examples.gemmini.benchmarks.matmul --matmul-add` to replay the sweep.

## Attention and ResNet layer schedules

The layer goals declare typed graphs independently of tiling. Each plan
uses verified TISA matmul kernels and checks the complete layer output
against a scalar graph interpreter on five inputs in Chipyard Verilator.
The first call is recorded cold. Selection uses the median of the four
warm calls, including all CPU operations and accelerator fences.

| Attention schedule | Warm cycles | Scratch bytes | Gemmini payload bytes |
|---|---:|---:|---:|
| Materialize all rows | 2692.5 | 160 | 168 |
| Two rows at a time | 3302.5 | 104 | 192 |
| Stream one row at a time | 4265 | 76 | 240 |
| Two rows with masked tile skipping | 3137 | 104 | 160 |
| Trim masked rows in the materialized schedule | **2663.5** | 160 | 144 |

Trimming removed 24 logical transfer bytes and won by 29 median cycles.
The measured ranges overlap, so the smaller payload is the stronger
result. With a 104-byte scratch cap, causal tile skipping gives the
fastest feasible schedule.

The ResNet block uses two 3×3 convolutions and an identity skip. The
gather schedule shares a 288-byte read-only index table across the two
convolutions and packs only the current input tile. This keeps the
accelerator work identical to the materialized plan but reduces the CPU
time spent calculating im2col pointers and bounds.

| ResNet schedule | Warm cycles | Scratch bytes | Gemmini payload bytes |
|---|---:|---:|---:|
| Materialize im2col | 31496.5 | 384 | 2144 |
| Pack four pixels at a time | 32210 | 112 | 2144 |
| Gather four pixels at a time | **21955.5** | 112 | 2144 |
| Pack four pixels with K tiles of three | 35137.5 | 108 | 2400 |
| Pack two pixels at a time | 40217 | 72 | 2432 |

Gather cut median cycles by **30.3%** relative to materialized im2col
with the same 40 Gemmini calls and the same 8128-cycle kernel estimate.
The estimate omits CPU packing, so the layer selector ranks these plans by
the measured whole-layer latency. See the
[replay command](../README.md#schedule-attention-and-a-resnet-block).
