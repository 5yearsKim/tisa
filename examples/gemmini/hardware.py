"""Timing inputs for the 2 x 2 Gemmini example's serial cost estimate."""

import tisa

from .state import ACC_SLOTS, SPAD_SLOTS, TILE_SIZE


@tisa.hardware
class GemminiDim2:
    dram = tisa.Memory(capacity_bytes=256 * 1024 * 1024, bandwidth_bytes_per_cycle=16)
    scratchpad = tisa.Memory(
        capacity_bytes=SPAD_SLOTS * TILE_SIZE**2,
        read_latency_cycles=4,
        bandwidth_bytes_per_cycle=2,
    )
    accumulator = tisa.Memory(
        capacity_bytes=ACC_SLOTS * TILE_SIZE**2 * 4,
        write_latency_cycles=2,
        bandwidth_bytes_per_cycle=8,
    )
    weights = tisa.Memory(capacity_bytes=2 * TILE_SIZE**2, bandwidth_bytes_per_cycle=2)
    control = tisa.Memory(capacity_bytes=32, bandwidth_bytes_per_cycle=4)
    mesh = tisa.MacArray(
        input_dtype=tisa.i8, accumulator_dtype=tisa.i32, macs_per_cycle=TILE_SIZE**2
    )
