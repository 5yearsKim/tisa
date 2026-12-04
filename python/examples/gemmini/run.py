"""Verify the Gemmini matmul and print estimated instruction costs."""

import tisa

from .hardware import GemminiDim2 as chip
from .instructions import gemmini
from .schedule import matmul_weight_stationary


mapping = {
    "dram_i8": chip.dram,
    "dram_i32": chip.dram,
    "spad": chip.scratchpad,
    "acc": chip.accumulator,
    "weights": chip.weights,
    "preload_b": chip.control,
    "load_stride": chip.control,
    "accumulate": chip.control,
    "matmul_compute_preloaded": chip.mesh,
    "matmul_compute_accumulated": chip.mesh,
}


def main():
    shape = {"M": 3, "K": 3, "N": 3}
    tisa.check_schedule(matmul_weight_stationary, shape=shape)
    print("Verified Gemmini matmul for M=3,K=3,N=3")

    target = gemmini.map_hardware(chip, mapping=mapping)
    result = target.build(matmul_weight_stationary, shape=shape)
    print(f"Estimated cycles: {result.cycles}")

    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")


if __name__ == "__main__":
    main()
