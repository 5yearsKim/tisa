"""Hardware resources for the 2 x 2 Gemmini example."""

import tisa

from .state import ACC_SLOTS, SPAD_SLOTS, TILE_SIZE


@tisa.hardware
class GemminiDim2:
    load = tisa.Engine()
    execute = tisa.Engine()
    store = tisa.Engine()

    dram = tisa.Memory(capacity_bytes=256 * 1024 * 1024)
    scratchpad = tisa.Memory(capacity_bytes=SPAD_SLOTS * TILE_SIZE**2)
    accumulator = tisa.Memory(capacity_bytes=ACC_SLOTS * TILE_SIZE**2 * 4)
    weights = tisa.Memory(capacity_bytes=2 * TILE_SIZE**2)
    control = tisa.Memory(capacity_bytes=76)
    mesh = tisa.MacArray(input_dtype=tisa.i8, accumulator_dtype=tisa.i32)
