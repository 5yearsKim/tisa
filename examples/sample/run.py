"""Verify tiled matmul and estimate its cost on the sample chip."""

import tisa

from .hardware import ExampleChip as chip
from .instructions import sample
from .schedule import matmul_tiled

mapping = {
    "host_i8": chip.dram,
    "host_i32": chip.dram,
    "spad": chip.sram0,
    "acc": chip.sram1,
    "mma": chip.array,
}


def main():
    shape = {"M": 3, "K": 3, "N": 3}
    tisa.check_schedule(matmul_tiled, shape=shape)
    print("Verified matmul_tiled for M=3,K=3,N=3")
    target = sample.map_hardware(chip, mapping=mapping)
    result = target.build(matmul_tiled, shape=shape)
    print(f"Estimated cycles: {result.cycles}")
    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")


if __name__ == "__main__":
    main()
