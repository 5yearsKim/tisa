"""Verify and estimate a Gemmini schedule, and optionally export a kernel."""

import argparse
from pathlib import Path

from .goal import conv2d, matmul
from .target import chip, gemmini, make_target, mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("matmul", "conv2d"), default="matmul")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        metavar="DIM",
        help="M K N for matmul, H W K for conv2d",
    )
    parser.add_argument(
        "--emit-c", type=Path, metavar="FILE", help="write the Gemmini SDK kernel"
    )
    args = parser.parse_args()
    if args.op == "conv2d":
        h, w, k = args.shape or (3, 3, 2)
        shape = dict(H=h, W=w, K=k, OH=h - k + 1, OW=w - k + 1)
        goal = conv2d
    else:
        shape = dict(zip(("M", "K", "N"), args.shape or (3, 3, 3)))
        goal = matmul
    try:
        selection = make_target().select(goal, shape=shape)
    except ValueError as error:
        parser.error(str(error))
    if selection.winner is None:
        reasons = ", ".join(
            f"{item.schedule.name} ({item.reason})" for item in selection.candidates
        )
        parser.error(f"no verified Gemmini {args.op} schedule available ({reasons})")
    schedule = selection.winner.schedule
    dimensions = ",".join(f"{name}={value}" for name, value in shape.items())
    print(f"Verified {schedule.name} for {dimensions}")
    result = selection.winner.estimate
    print(f"Estimated cycles: {result.cycles}")

    for name, cost in result.by_instruction.items():
        print(f"  {name}: {cost.count} calls, {cost.cycles} cycles")

    if args.emit_c:
        schedule.export(args.emit_c, shape=selection.shape, symbol=f"gemmini_{args.op}")


if __name__ == "__main__":
    main()
