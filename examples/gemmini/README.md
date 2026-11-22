# Gemmini integer profile

[instructions.tisa](instructions.tisa) imports [state.tisa](state.tisa) and models
2×2 signed-integer Gemmini tiles. Data movement and compute use zero-based local
row addresses and explicit row and column counts. The two host regions model
separate i8 and i32 memory ranges. [Gemmini memory addressing](https://github.com/ucb-bar/gemmini#memory-addressing-scheme)

| Instruction | RoCC function | Supported behavior |
| --- | --- | --- |
| `config_mvin(host_stride)` | 0, selector 1 | Set the load byte stride for the primary `mvin` channel. |
| `config_mvout(host_stride)` | 0, selector 2 | Set the store byte stride independently of the load stride. |
| `config_ex(dataflow, a_transpose, b_transpose)` | 0, selector 0 | Select output-stationary (0) or weight-stationary (1), with the documented transpose combinations, unit local strides, and identity scaling. |
| `mvin(host_addr, local_row, rows, cols, dst_bank)` | 2 | Load i8 into scratchpad bank 0 or overwrite i32 accumulator bank 1. |
| `mvout(host_addr, local_row, rows, cols, src_bank, full_width)` | 3 | Store i8 from scratchpad bank 0 or full-width i32 from accumulator bank 1. |
| `matmul_preload(bd_addr, bd_cols, bd_rows, c_addr, c_cols, c_rows)` | 6 | Save the preload and result addresses and shapes. The preload provides B in weight-stationary mode or D in output-stationary mode. |
| `matmul_compute_preloaded(a_row, a_cols, a_rows, bd_addr, bd_cols, bd_rows)` | 4 | Load the saved preload and compute A × B + D. |
| `matmul_compute_accumulated(a_row, a_cols, a_rows, bd_addr, bd_cols, bd_rows)` | 5 | Reuse retained B in weight-stationary mode or add to the retained sums in output-stationary mode. |

The i8 host region starts at `0x1000` with two bytes per physical row. The i32
region starts at `0x2000` with eight bytes per physical row. Configure the load
and store byte strides independently. For two-row transfers the stride must
be a multiple of the selected region's row width. A zero load stride repeats
the source row. Two-row stores require distinct destination rows. For example,
with a load stride of four bytes, `mvin(0x1000, 3, 2, 1, 0)` copies column zero
of host rows 0 and 2 into scratchpad rows 3 and 4.
[Gemmini data movement and configuration](https://github.com/ucb-bar/gemmini#data-movement)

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
of `rs1` distinguish the three configuration commands. `InstructionWord`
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

## Remaining profile limits

- Data movement uses the modeled host regions and transfers up to 2×2. Load
  scaling, alternate load channels, and zero-fill from host address zero
  remain open. Accumulator loads use overwrite, and accumulator stores use
  full-width readback.
- Execution uses unit local strides and accumulator destinations or
  suppressed writeback. Scaling, activation, scratchpad result conversion,
  pooling, and the loop commands remain outside this profile.
- Encodings and results are tested in tisa. Comparison against a matching
  Gemmini-enabled Spike or RTL configuration is still pending.
