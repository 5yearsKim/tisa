"""Physical resources and timing for the sample chip."""

import tisa


@tisa.hardware
class ExampleChip:
    load = tisa.Engine()
    execute = tisa.Engine()
    store = tisa.Engine()

    dram = tisa.Memory(capacity_bytes=1024)
    sram0 = tisa.Memory(capacity_bytes=8)
    sram1 = tisa.Memory(capacity_bytes=32)
    array = tisa.MacArray(input_dtype=tisa.i8, accumulator_dtype=tisa.i32)


# Illustrative timings for the sample instruction stream.
sample_timing = tisa.TimingModel(
    operations={
        "load": tisa.OpTiming(ExampleChip.load, latency_cycles=42, interval_cycles=4),
        "zero": tisa.OpTiming(ExampleChip.execute, latency_cycles=1, interval_cycles=1),
        "mma": tisa.OpTiming(ExampleChip.execute, latency_cycles=4, interval_cycles=4),
        "store": tisa.OpTiming(ExampleChip.store, latency_cycles=32, interval_cycles=4),
    }
)
