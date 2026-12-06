"""Verify and estimate the Gemmini matmul, and optionally export a kernel."""

import argparse
from pathlib import Path

from .goal import matmul
from .target import chip, gemmini, make_target, mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=3, metavar=("M", "K", "N"), default=(3, 3, 3)
    )
    parser.add_argument(
        "--emit-c", type=Path, metavar="FILE", help="write the Gemmini SDK kernel"
    )
    args = parser.parse_args()
    shape = dict(zip(("M", "K", "N"), args.shape))
    try:
        selection = make_target().select(matmul, shape=shape)
    except ValueError as error:
        parser.error(str(error))
    if selection.winner is None:
        reasons = ", ".join(
            f"{item.schedule.name} ({item.reason})" for item in selection.candidates
        )
        parser.error(f"no verified Gemmini matmul schedule available ({reasons})")
    schedule = selection.winner.schedule
    print(f"Verified {schedule.name} for M={shape['M']},K={shape['K']},N={shape['N']}")
    result = selection.winner.estimate
    print(f"Estimated cycles: {result.cycles}")

    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")

    if args.emit_c:
        schedule.export(args.emit_c, shape=selection.shape, symbol="gemmini_matmul")


if __name__ == "__main__":
    main()
