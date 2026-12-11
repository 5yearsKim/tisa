"""Format goal contracts for inspection."""

from ..states.definition import format_dimension
from .definition import GoalDefinition, Tensor


def format_goal(goal: GoalDefinition) -> str:
    def format_tensor(tensor: Tensor) -> str:
        shape = ",".join(map(format_dimension, tensor.layout.shape)) or "()"
        return f"{tensor.name}: {tensor.layout.dtype}[{shape}]"

    dimensions = f"<{', '.join(goal.dimensions)}>" if goal.dimensions else ""
    inputs = ", ".join(map(format_tensor, goal.inputs))
    outputs = ", ".join(map(format_tensor, goal.outputs))
    lines = [f"goal {goal.name}{dimensions}({inputs}) -> {outputs}"]
    if goal.requirements:
        lines.append("  requires " + " && ".join(map(str, goal.requirements)))
    if goal.objective:
        lines.append(f"  minimize {goal.objective}")
    lines.append("{")
    for keyword, conditions in (
        ("requires", goal.preconditions),
        ("ensure", goal.postconditions),
    ):
        for condition in conditions:
            scope = "".join(
                f"for {name} in 0..{bound}: " for name, bound in condition.loops
            )
            lines.append(f"  {scope}{keyword} {condition.predicate}")
    lines.append("}")
    return "\n".join(lines)
