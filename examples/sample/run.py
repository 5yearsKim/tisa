"""Verify tiled matmul and estimate its cost on the sample chip."""

from . import schedule as _schedule  # Register the vendor's schedules.
from .goal import matmul
from .hardware import ExampleChip as chip
from .instructions import sample

mapping = {
    "host_i8": chip.dram,
    "host_i32": chip.dram,
    "spad": chip.sram0,
    "acc": chip.sram1,
    "mma": chip.array,
}


def main() -> None:
    shape = {"M": 3, "K": 3, "N": 3}
    target = sample.map_hardware(chip, mapping=mapping)
    selection = target.select(matmul, shape=shape)
    if selection.winner is None:
        raise RuntimeError(f"no verified sample matmul schedule for {shape}")
    print(f"Verified {selection.winner.schedule.name} for M=3,K=3,N=3")
    result = selection.winner.estimate
    print(f"Estimated cycles: {result.cycles}")
    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")


if __name__ == "__main__":
    main()
