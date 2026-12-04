"""Timing inputs for the 2 x 2 Gemmini example's serial cost estimate."""

import tisa


@tisa.hardware
class GemminiDim2:
    dram = tisa.Memory(capacity_bytes=256 * 1024 * 1024, bandwidth_bytes_per_cycle=16)
    scratchpad = tisa.Memory(capacity_bytes=32, read_latency_cycles=4, bandwidth_bytes_per_cycle=2)
    accumulator = tisa.Memory(capacity_bytes=64, write_latency_cycles=2, bandwidth_bytes_per_cycle=8)
    weights = tisa.Memory(capacity_bytes=4, bandwidth_bytes_per_cycle=2)
    control = tisa.Memory(capacity_bytes=20, bandwidth_bytes_per_cycle=4)
    mesh = tisa.MacArray(input_dtype=tisa.i8, accumulator_dtype=tisa.i32, macs_per_cycle=4)
