"""Verify tiled matmul and estimate its cost on the sample chip."""

import argparse

from . import schedule as _schedule  # Register the vendor's schedules.
from .contract import matmul
from .hardware import ExampleChip as chip
from .hardware import sample_timing
from .instructions import sample

mapping = {
    "host_i8": chip.dram,
    "host_i32": chip.dram,
    "spad": chip.sram0,
    "acc": chip.sram1,
    "mma": chip.array,
}


def get_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        metavar=("M", "K", "N"),
        default=(3, 3, 3),
        help="matmul dimensions (default: 3 3 3)",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args(argparse.ArgumentParser(description=__doc__))
    shape = dict(zip(("M", "K", "N"), args.shape, strict=True))
    target = sample.map_hardware(chip, mapping=mapping, timing=sample_timing)
    selection = target.select(matmul, shape=shape)
    if selection.winner is None:
        raise RuntimeError(f"no verified sample matmul schedule for {shape}")
    dimensions = ",".join(f"{name}={value}" for name, value in shape.items())
    print(f"Verified {selection.winner.schedule.name} for {dimensions}")
    result = selection.winner.estimate
    print(f"Estimated cycles: {result.cycles}")
    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")


if __name__ == "__main__":
    main()
