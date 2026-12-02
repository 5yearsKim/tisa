# Gemmini integer profile

Load [instructions.tisa](instructions.tisa) to use the whole ISA. It imports
the shared [state.tisa](state.tisa) and three instruction families.

- Loads, stores, their configuration, and `flush`. [data_movement.tisa](data_movement.tisa)
- Execution configuration, preload, compute, and tiled matmul. [matmul.tisa](matmul.tisa)
- Convolution setup and launch. [convolution.tisa](convolution.tisa)

## Chipyard hardware profile

The [hardware profile](hardware.tisa) records the memory capacities of
Chipyard's `HwisaGemminiDim2Config` and maps every Gemmini ISA bank. It covers
capacity checks. Cycle estimates require timing rules for the instructions a
schedule executes.

## Export a matmul schedule

Use `tisa-check` to verify a concrete shape and emit a callable RV64 function.

```sh
bazel run //:tisa-check -- examples/gemmini/matmul_schedule.tisa \
  --shape M=2,K=4,N=2 --emit-gemmini-asm > kernel.S
```

The [schedule](matmul_schedule.tisa) uses native Gemmini instructions. The
exporter unrolls its TISA loops, and each `loop_ws` remains a single Gemmini
launch. `address(A, byte_offset)` refers to a byte offset from the caller's
buffer. The offset defaults to zero. The two i8 inputs follow goal declaration
order and the single i32 output is the third argument. Dense placements use
`in $dram_i8` and `in $dram_i32`. Write `may_overwrite $bank` to declare
that the schedule can modify a whole configuration or scratchpad bank.

Link `kernel.S` with the [C smoke test](../workloads/matmul_smoke.c) using
your RISC-V toolchain. Run the ELF with a Gemmini-enabled Spike configuration
with `DIM=2`, 16 scratchpad rows, and 8 accumulator rows.

```sh
riscv64-unknown-elf-gcc -O2 -static -march=rv64gc -mabi=lp64d \
  kernel.S examples/workloads/matmul_smoke.c -o matmul.elf
spike --extension=gemmini pk matmul.elf
```

The smoke test checks the 2×4 by 4×2 multiplication across two calls,
including an output element just past the matrix. Use `M=4` to emit two tile
launches with different input and output byte offsets.

## ISA profile

The profile models 2×2 signed-integer Gemmini tiles. Data movement and
compute use zero-based local row addresses and explicit row and column counts.
The two host regions model separate i8 and i32 memory ranges.
[Gemmini memory addressing](https://github.com/ucb-bar/gemmini#memory-addressing-scheme)

| Instruction | RoCC function | Supported behavior |
| --- | --- | --- |
| `config_mvin(host_stride, channel)` | 0, selector 1 | Set the byte stride for channel 0 (`mvin`), 1 (`mvin2`), or 2 (`mvin3`). |
| `config_mvin_narrow(host_stride, channel)` | 0, selector 1 | Set a load channel to use i8 inputs for residual accumulation. |
| `config_mvout(host_stride)` | 0, selector 2 | Set the store byte stride independently of the load stride. |
| `config_mvout_relu(host_stride)` | 0, selector 2 | Set the store byte stride and enable ReLU for i8 accumulator readback. |
| `config_ex(dataflow, a_transpose, b_transpose)` | 0, selector 0 | Select output-stationary (0) or weight-stationary (1), with the documented transpose combinations, unit local strides, and identity scaling. |
| `mvin(host_addr, local_row, rows, cols, dst_bank)` | 2 | Load i8 into scratchpad bank 0 or overwrite i32 accumulator bank 1. |
| `mvin2(...)`, `mvin3(...)` | 1, 14 | Use the same operands and load effects as `mvin`, with independent strides. |
| `mvout(host_addr, local_row, rows, cols, src_bank, full_width)` | 3 | Store i8 from scratchpad bank 0 or full-width i32 from accumulator bank 1. |
| `mvout_spad(dst_row, dst_stride, src_row, rows, cols, src_bank)` | 23 | Copy into scratchpad or convert accumulator values to i8 and store them there. The destination stride is in scratchpad rows. |
| `matmul_preload(bd_addr, bd_cols, bd_rows, c_addr, c_cols, c_rows)` | 6 | Save the preload and result addresses and shapes. The preload provides B in weight-stationary mode or D in output-stationary mode. |
| `matmul_compute_preloaded(a_row, a_cols, a_rows, bd_addr, bd_cols, bd_rows)` | 4 | Load the saved preload and compute A × B + D. |
| `matmul_compute_accumulated(a_row, a_cols, a_rows, bd_addr, bd_cols, bd_rows)` | 5 | Reuse retained B in weight-stationary mode or add to the retained sums in output-stationary mode. |
| `flush(skip)` | 7 | Accept 0 for retry or 1 for skip. Modeled state stays unchanged because the profile abstracts away address translation. |
| `loop_ws_config_bounds(i_tiles, j_tiles, k_tiles, pad_i, pad_j, pad_k)` | 9 | Set output-row, output-column, and reduction tile counts and their final-tile padding. |
| `loop_ws_config_addrs_ab(a_addr, b_addr)` | 10 | Set host byte addresses for A and B. |
| `loop_ws_config_addrs_dc(d_addr, c_addr)` | 11 | Set host byte addresses for D and C. |
| `loop_ws_config_strides_ab(a_stride, b_stride)` | 12 | Set A and B host row strides in elements. |
| `loop_ws_config_strides_dc(d_stride, c_stride)` | 13 | Set D and C host row strides in elements. |
| `loop_ws(ex_accumulate, a_transpose, b_transpose)` | 8 | Launch the tiled weight-stationary multiply with full-width i32 output. |
| `loop_ws_config_spad_ab(a_row, b_end)` | 24 | Set the first A row and the exclusive end of B in scratchpad. |
| `loop_ws_spad(ex_accumulate, a_transpose, b_transpose, c_row)` | 8, scratchpad mode | Multiply matrices already in scratchpad and write i8 results starting at `c_row`. |
| `loop_ws_resadd(relu)` | 8, residual-add mode | Add host i8 tensors elementwise using the accumulator, with optional ReLU on i8 writeback. |
| `loop_conv_ws_config_1` through `loop_conv_ws_config_6` | 16–21 | Set tensor and tile dimensions, padding, strides, dilation, pooling, and host addresses. |
| `loop_conv_ws` | 15 | Launch weight-stationary convolution and optionally pool and store i8 output. |

The i8 host region starts at `0x1000` with two bytes per physical row. The i32
region starts at `0x2000` with eight bytes per physical row. Configure the load
and store byte strides independently. For two-row transfers the stride must
be a multiple of the selected region's row width. A zero load stride repeats
the source row. Two-row stores require distinct destination rows. For example,
with a load stride of four bytes, `mvin(0x1000, 3, 2, 1, 0)` copies column zero
of host rows 0 and 2 into scratchpad rows 3 and 4.
[Gemmini data movement and configuration](https://github.com/ucb-bar/gemmini#data-movement)

The `mvin2` and `mvin3` variants reuse the `mvin` body. Each overrides its
literal `channel` binding and RoCC function code. The load body reads the
selected entry of `$load_stride`, and `config_mvin` packs the channel in
`rs1[3:5]`. [Gemmini encoding macros](https://github.com/ucb-bar/gemmini-rocc-tests/blob/dev/include/gemmini.h)

Preload and compute take packed 32-bit local addresses as logical operands.
Use `0xffffffff` for a zero B or D or to suppress C writeback. For an accumulator
C, set bit 31 and set bit 30 to accumulate into the old C. Compute zero-pads
partial input rectangles, crops to the configured result shape, and wraps
signed 32-bit sums. Weight-stationary commands retain B, and output-stationary
commands retain the running sums, including when C writeback is suppressed.
[Gemmini matmul sequences](https://github.com/ucb-bar/gemmini#core-matmul-sequences) ·
[Spike functional model](https://github.com/ucb-bar/libgemmini/blob/master/gemmini.cc)

Each instruction above has a nested `encoding` block. The C++ encoder packs
the operand fields, and the decoder uses the RoCC function and fixed fields
to recover the instruction and operands. For function 0, the fixed low bits
of `rs1` distinguish the configuration commands. `encode_instruction_word`
generates the 32-bit RoCC word from the target's custom opcode and source
register numbers. [Gemmini software encoding macros](https://github.com/ucb-bar/gemmini-rocc-tests/blob/dev/include/gemmini.h) ·
[RoCC format](https://github.com/ucb-bar/hwacha-template/blob/master/tests/rocc.h)

Use `preload_row=-1`, `output_c=-1`, and zero for the other control registers
to start with an empty preload and no retained data. Set the load and store
strides and dataflow with the configuration commands. The tests encode,
decode, and execute a load, preload, compute, and store sequence. They also
check non-contiguous host strides, partial tiles, and retained sums.

```sh
bazel test //:gemmini_test
```

## Tiled matmul with `loop_ws`

Set weight-stationary mode and the transpose flags with `config_ex`, the
byte strides for A, B, and D with load channels 0, 1, and 2, and the store
byte stride with `config_mvout`. Issue the five loop setup commands before
launching. The loop element strides locate tile origins in host memory.
The load and store byte strides locate successive rows within each tile.
[Gemmini software encoding macros](https://github.com/ucb-bar/gemmini-rocc-tests/blob/dev/include/gemmini.h)

For a 2×3 A times a 3×2 B, use `i_tiles=1`, `j_tiles=1`, `k_tiles=2`
and `pad_k=1`. With
`A=[[1,2,3],[4,5,6]]`, `B=[[7,8],[9,10],[11,12]]`, and
`D=[[1,2],[3,4]]`, launching with `ex_accumulate=1` gives
`C=[[59,66],[142,158]]`. With `D=0` as an address, accumulation
starts from the existing accelerator accumulator. Zero A or B addresses
reuse staged scratchpad tiles, and a zero C address suppresses host writeback.
[Gemmini loop matmul](https://github.com/ucb-bar/gemmini#gemmini_loop_ws-matmul-loop-ws-dataflow) ·
[Spike functional model](https://github.com/ucb-bar/libgemmini/blob/master/gemmini.cc)

The tisa declaration uses bounded `for` blocks for staging and writeback
and a `sum` over K tiles for each output tile. All equations use the
pre-instruction state. `writes within` declares the maximum footprint, and
checked host grids verify the actual offsets and reject overlapping stores.
The evaluator commits the staged updates together after all checks pass.
The double-buffered profile allows up to four staging tiles across A and B
and two accumulator tiles per launch.

## Chaining matmul through scratchpad

`loop_ws_config_spad_ab` locates A from the start and B from the end. For one
2×2 B tile, `b_end=8` reads rows 6 and 7. `loop_ws_spad` takes the C row in
the launch word and skips the host A, B, and bias loads. The implementation
stores a saturated i8 result in scratchpad and keeps the i32 sum in the
accumulator. Another launch can point its A address at the result.
`mvout_spad` provides a standalone transfer into scratchpad using the same
i8 store conversion for accumulator values.

Gemmini declares function 25 for scratchpad C configuration. The RTL and
software launch macro used here take C from the high half of the launch's
`rs2` word. [Gemmini LoopMatmul RTL](https://github.com/ucb-bar/gemmini/blob/master/src/main/scala/gemmini/LoopMatmul.scala) · [Gemmini launch macro](https://github.com/ucb-bar/gemmini-rocc-tests/blob/dev/include/gemmini.h#L376)

## Residual add

Use `loop_ws_config_bounds` with `k_tiles=0` and `pad_k=0`, set the A, B,
and C host addresses and strides, and use `config_mvin_narrow` on channels
0 and 1. Configure i8 readback with `config_mvout` or
`config_mvout_relu`, then match that ReLU setting on `loop_ws_resadd`.
A zero A address uses the retained accumulator values, a zero B address
skips the addition, and a zero C address suppresses host writeback.
[Gemmini residual-add software](https://github.com/ucb-bar/gemmini-rocc-tests/blob/dev/include/gemmini.h#L3161)

## Tiled convolution with `loop_conv_ws`

Select weight-stationary mode with `config_ex(1, 0, 0)`. For ordinary
unpooled NHWC stores, use `config_mvout` to set the byte stride between
adjacent output pixels. Then issue the six setup commands and launch.

| Setup | Fields |
| --- | --- |
| `loop_conv_ws_config_1` | Global input and output dimensions, convolution stride, and global padding. |
| `loop_conv_ws_config_2` | Kernel dimension, pooling shape and stride, and tile batch, pooled row, pooled column, and output channel counts. |
| `loop_conv_ws_config_3` | Tile kernel dimensions, input channels, input column dimension, and padding at the tile edges. |
| `loop_conv_ws_config_4` | Kernel dilation, remaining pooling padding, tile output dimensions, and host element strides. |
| `loop_conv_ws_config_5` | Weight and output byte addresses. |
| `loop_conv_ws_config_6` | Bias and input byte addresses. |

The encoding follows the Gemmini RTL field layout, including the 10-bit
kernel dilation and 11-bit pooling pad fields in setup command 4.
[Gemmini LoopConv RTL](https://github.com/ucb-bar/gemmini/blob/master/src/main/scala/gemmini/LoopConv.scala)

The launch uses bounded tisa loops for loads, reduction, and stores.
It supports tile-edge zero padding, convolution stride, input and kernel
dilation, stride-two 1×1 downsampling, kernel rotation, the input, output
and weight layout flags, and one channel per depthwise launch. Optional
max pooling compares the converted i8 values, with zeros outside the
convolution result. Readback saturates to i8 and pooling can select ReLU.

A zero input or weight address reuses the selected logical staging bank.
Bank ID zero alternates on each launch. IDs one and two select a specific
bank. A nonzero bias address starts the sum from bias, or from zero with
`no_bias=1`. A zero bias address adds to the retained i32 sums. A zero
output address retains those sums for another launch and suppresses the
host store. The accumulator half advances after a launch with a nonzero
output address. The evaluator checks host bounds and write overlap before
committing the launch.

The padded integration test loads image values 1 through 9 from `0x1000`,
weights `[[1,2],[3,4]]` from `0x1009`, and a bias of 5 from `0x2000`.
It stores the 4×4 output at `0x1010`. The top-left output is 9, and the
first interior output is 42.

```sh
bazel test //:gemmini_test --test_output=errors
```

## Remaining profile limits

- Data movement uses the modeled host regions and transfers up to 2×2. Load
  scaling and zero-fill from host address zero remain open. Direct
  accumulator loads use full-width overwrite. Narrow accumulator loads are
  modeled inside the residual-add loop. Host `mvout` uses full-width
  accumulator readback.
- Matmul uses unit local strides. Host `loop_ws` matmul uses full-width
  results and bias and the default scratchpad selectors. The scratchpad
  launch uses preloaded A and B and identity scaling. Residual add covers
  identity-scaled i8 input and output.
- Convolution models tiles of up to two batches, two input and output channels,
  4×4 input and output windows, 2×2 kernels, and 2×2 pooling windows in the small
  host regions. It uses identity scaling and logical staging banks for the
  convolution loop's scratchpad and accumulator data. Arbitration, physical
  scratchpad aliasing with primitive instructions, and other activations
  remain outside this profile.
- The tisa tests cover encodings and modeled results. The exported matmul
  schedule also runs on a matching Gemmini-enabled Spike configuration.
