"""Generate portable TISA contracts from the demo's patterns and tensor signatures."""

import argparse
from pathlib import Path

from tisa_adapter import (
    GraphPattern,
    TensorGraph,
    TensorSpec,
    generate_portable_contracts,
    ops,
)

DEFAULT_WORK_DIR = Path(__file__).resolve().parents[2] / "build" / "tisa_adapter"


def conv_bias_relu(
    x: ops.TensorNode, weight: ops.TensorNode, bias: ops.TensorNode
) -> ops.TensorNode:
    return ops.nn.relu(ops.add(ops.nn.conv2d(x, weight), bias))


MM_PATTERN = GraphPattern(
    "mm", ops.matmul, {"a": TensorSpec((2, 2)), "b": TensorSpec((2, 2))}
)
CONV_BIAS_RELU_PATTERN = GraphPattern(
    "conv_bias_relu",
    conv_bias_relu,
    {
        "x": TensorSpec((1, 1, 3, 3)),
        "weight": TensorSpec((1, 1, 2, 2)),
        "bias": TensorSpec((1, 1, 1, 1)),
    },
)
PATTERNS = (MM_PATTERN, CONV_BIAS_RELU_PATTERN)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    path = generate_portable_contracts(
        (TensorGraph(pattern) for pattern in PATTERNS), path=args.work_dir / "contracts.py"
    )
    print(f"Generated {path}")


if __name__ == "__main__":
    main()
