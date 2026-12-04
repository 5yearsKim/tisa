"""Format goal contracts for inspection."""

from .dimensions import format_dimension


def format_goal(goal):
    def format_tensor(tensor):
        shape = ",".join(map(format_dimension, tensor.layout.shape))
        return f"{tensor.name}: {tensor.layout.dtype}[{shape}]"

    dimensions = f"<{', '.join(goal.dimensions)}>" if goal.dimensions else ""
    inputs = ", ".join(map(format_tensor, goal.inputs))
    lines = [
        f"goal {goal.name}{dimensions}({inputs}) -> {format_tensor(goal.output)}"
    ]
    if goal.requirements:
        lines.append("  requires " + " && ".join(goal.requirements))
    if goal.objective:
        lines.append(f"  minimize {goal.objective}")
    lines.extend((
        "{",
        f"  {goal.output.name}[{goal.row},{goal.column}] = {goal.expression}",
        "}",
    ))
    return "\n".join(lines)

