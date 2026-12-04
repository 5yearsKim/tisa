"""Physical resources and timing for the sample chip."""

import tisa


@tisa.hardware
class ExampleChip:
    dram = tisa.Memory(
        capacity_bytes=1024,
        read_latency_cycles=40,
        write_latency_cycles=30,
        bandwidth_bytes_per_cycle=16,
    )

    # Each SRAM transfers one full tile per cycle with no startup latency.
    sram0 = tisa.Memory(capacity_bytes=8, bandwidth_bytes_per_cycle=4)
    sram1 = tisa.Memory(capacity_bytes=32, bandwidth_bytes_per_cycle=16)

    array = tisa.MacArray(
        input_dtype=tisa.i8,
        accumulator_dtype=tisa.i32,
        macs_per_cycle=2,
    )
