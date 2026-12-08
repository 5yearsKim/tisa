"""Bind the Gemmini ISA and opcode timing to the example chip."""

from tisa import OpTiming, TimingModel

from . import schedule as _schedule  # Register the vendor's schedules.
from .hardware import GemminiDim2 as chip
from .instructions import gemmini

mapping = {
    **{
        name: chip.control
        for name in gemmini.state.__tisa_fields__
        if name.startswith("conv_")
    },
    "loop_conv_ws": chip.mesh,
    "dram_i8": chip.dram,
    "dram_i32": chip.dram,
    "spad": chip.scratchpad,
    "acc": chip.accumulator,
    "weights": chip.weights,
    "preload_weights": chip.weights,
    "output_row": chip.control,
    "output_rows": chip.control,
    "output_cols": chip.control,
    "output_mode": chip.control,
    "load_stride": chip.control,
    "accumulate": chip.control,
    "matmul_compute_preloaded": chip.mesh,
    "matmul_compute_accumulated": chip.mesh,
}

# Warm-memory service timings measured on the patched DIM=2 build.
_mvin_by_rows = {
    1: OpTiming(chip.load, latency_cycles=20, interval_cycles=2),
    2: OpTiming(chip.load, latency_cycles=21, interval_cycles=2),
}
_mvout_by_rows = {
    1: OpTiming(chip.store, latency_cycles=2, interval_cycles=4),
    2: OpTiming(chip.store, latency_cycles=3, interval_cycles=5),
}
# The pair latency was measured in isolation. The start interval is illustrative.
_execute_pair = OpTiming(chip.execute, latency_cycles=10, interval_cycles=3)

gemmini_timing = TimingModel(
    operations={
        "config_mvin": OpTiming(chip.load, latency_cycles=1, interval_cycles=1),
        "mvin": lambda operands: _mvin_by_rows[operands["rows"]],
        "matmul_preload": OpTiming(chip.execute, latency_cycles=2, interval_cycles=1),
        "matmul_compute_preloaded": OpTiming(
            chip.execute, latency_cycles=6, interval_cycles=3
        ),
        "matmul_compute_accumulated": OpTiming(
            chip.execute, latency_cycles=6, interval_cycles=3
        ),
        ("matmul_preload", "matmul_compute_preloaded"): _execute_pair,
        ("matmul_preload", "matmul_compute_accumulated"): _execute_pair,
        "mvout": lambda operands: _mvout_by_rows[operands["rows"]],
        **{
            f"loop_conv_ws_config_{index}": OpTiming(
                chip.execute, latency_cycles=1, interval_cycles=1
            )
            for index in range(1, 7)
        },
        # Price each native convolution launch as one execute operation.
        "loop_conv_ws": OpTiming(chip.execute, latency_cycles=24, interval_cycles=24),
    }
)
