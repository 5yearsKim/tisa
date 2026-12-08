"""Generate two symbolic matmul and ReLU goals for Gemmini.

Repeated dimension names require equal sizes. B is a batch axis and may be 1.
Vendors check kernel limits such as tile alignment during schedule selection.
"""

from tisa_integrations import GoalGenerator, GraphPattern, TensorSpec
from tisa_integrations.graph import TensorNode
from tisa_integrations.ops import matmul, nn


def matmul_relu(a: TensorNode, b: TensorNode) -> TensorNode:
    return nn.relu(matmul(a, b))


patterns = [
    GraphPattern(
        name="batched_matmul_relu",
        graph=matmul_relu,
        inputs={
            "a": TensorSpec(("B", "M", "K"), dtype="int8"),
            "b": TensorSpec(("B", "K", "N"), dtype="int8"),
        },
    ),
    GraphPattern(
        name="batched_matmul_relu_shared_weights",
        graph=matmul_relu,
        inputs={
            "a": TensorSpec(("B", "M", "K"), dtype="int8"),
            "b": TensorSpec(("K", "N"), dtype="int8"),
        },
    ),
]

if __name__ == "__main__":
    generator = GoalGenerator(isa_import="gemmini.instructions:gemmini")
    generator.generate(patterns, path="build/goals.py")
