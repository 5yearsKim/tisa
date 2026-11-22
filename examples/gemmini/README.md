# Gemmini weight-stationary subset

[instructions.tisa](instructions.tisa) imports [state.tisa](state.tisa) and models
a signed integer, weight-stationary Gemmini profile with 2×2 full tiles. It uses
aligned tile indices. For a local row address in this profile, divide the
unflagged row address by two after checking alignment. The model uses small,
separate host memory regions for contiguous i8 and i32 tiles. The scratchpad
and accumulator have independent local tile indices. [Gemmini memory addressing](https://github.com/ucb-bar/gemmini#memory-addressing-scheme)

| tisa instruction | Gemmini command and supported case |
| --- | --- |
| `mvin(src, dst)` | Transfer an i8 tile from host memory to the scratchpad. |
| `mvin_acc(src, dst)` | Transfer an i32 tile from host memory and overwrite the accumulator. |
| `mvout(src, dst)` | Transfer a full-width i32 accumulator tile to host memory. |
| `mvout_spad(src, dst)` | Transfer an i8 scratchpad tile to host memory. |
| `matmul_preload(b, c, add_to_acc)` | Save the scratchpad address of B, accumulator destination C, and destination accumulate flag. |
| `matmul_compute_preloaded(a, d, use_bias)` | Read B from its saved address, retain those weights, and compute A × B + D. |
| `matmul_compute_accumulated(a, d, use_bias)` | Compute using the retained weights and the current saved destination. |

`use_bias=0` represents the zero-D address and takes a valid placeholder tile
index for `d`. `use_bias=1` reads D from scratchpad. An `add_to_acc` value of one
adds the result to the old C tile. Zero overwrites C. The model wraps the
accumulator result to signed i32. These are decoded operands. Register packing,
scale, activation, and stride configuration are outside this profile.
[Gemmini command reference](https://github.com/ucb-bar/gemmini#isa) ·
[Spike functional model](https://github.com/ucb-bar/libgemmini/blob/master/gemmini.cc)

Use `preload_b=-1`, `output_c=-1`, `accumulate=0`, and `weights_ready=0` to
represent an initial state with no programmed destination or retained weights.
Supply the memory contents and the initial weights bank as usual. The tests
execute a sequence with shared state and verify that preload saves addresses,
compute reads the current B, accumulated compute reuses the retained B, and
move-out returns the result. Run the sequence checks from the repository root.

```sh
bazel test //:gemmini_test
```

## Remaining ISA work

- Partial tiles, unaligned row windows, and configurable strides need 2D
  regions with padding and partial writes. A single byte-addressed host memory
  model would also let i8 and i32 views share bytes.
- Configuration commands and output-stationary mode need additional register
  state and conditional equations. Scaled accumulator readback needs exact
  rounding, narrowing, and activation semantics for the selected hardware
  configuration.
- Loop matmul, convolution, and pooling need repeated or reduce-style updates.
  TLB flush and command overlap need a model of translation and command
  completion. [Gemmini configuration](https://github.com/ucb-bar/gemmini#configuration) ·
  [Gemmini loop instructions](https://github.com/ucb-bar/gemmini#loop-instructions)

The tests run the tisa model. A command-encoding adapter and comparison against
Gemmini-enabled Spike or RTL are future verification work.
