"""Verify and estimate the Gemmini matmul, and optionally export a kernel."""

import argparse
from pathlib import Path

import tisa

from .export import write_gemmini_asm, write_gemmini_c
from .hardware import GemminiDim2 as chip
from .instructions import gemmini
from .lowering import lower_gemmini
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("M", "K", "N"), default=(3, 3, 3))
    parser.add_argument("--emit-c", type=Path, metavar="FILE", help="write the Gemmini SDK kernel")
    parser.add_argument("--emit-asm", type=Path, metavar="FILE", help="write the RV64 assembly kernel")
    args = parser.parse_args()
    if args.emit_c and args.emit_asm and args.emit_c.resolve() == args.emit_asm.resolve():
        parser.error("choose different files for C and assembly")
    shape = dict(zip(("M", "K", "N"), args.shape))
    tisa.check_schedule(matmul_weight_stationary, shape=shape)
    print(f"Verified Gemmini matmul for M={shape['M']},K={shape['K']},N={shape['N']}")

    target = gemmini.map_hardware(chip, mapping=mapping)
    result = target.build(matmul_weight_stationary, shape=shape)
    print(f"Estimated cycles: {result.cycles}")

    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")

    if args.emit_c or args.emit_asm:
        commands = lower_gemmini(matmul_weight_stationary, shape=shape)
        if args.emit_c:
            write_gemmini_c(commands, args.emit_c)
        if args.emit_asm:
            write_gemmini_asm(commands, args.emit_asm)


if __name__ == "__main__":
    main()
