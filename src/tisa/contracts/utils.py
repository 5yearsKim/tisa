"""Format TISA contracts for inspection."""

from ..states.definition import format_dimension
from .definition import ContractDefinition, Tensor


def format_contract(contract: ContractDefinition) -> str:
    def format_tensor(tensor: Tensor) -> str:
        shape = ",".join(map(format_dimension, tensor.layout.shape)) or "()"
        return f"{tensor.name}: {tensor.layout.dtype}[{shape}]"

    dimensions = f"<{', '.join(contract.dimensions)}>" if contract.dimensions else ""
    inputs = ", ".join(map(format_tensor, contract.inputs))
    outputs = ", ".join(map(format_tensor, contract.outputs))
    lines = [f"contract {contract.name}{dimensions}({inputs}) -> {outputs}"]
    if contract.requirements:
        lines.append("  requires " + " && ".join(map(str, contract.requirements)))
    if contract.objective:
        lines.append(f"  minimize {contract.objective}")
    lines.append("{")
    for keyword, conditions in (
        ("requires", contract.preconditions),
        ("ensure", contract.postconditions),
    ):
        for condition in conditions:
            scope = "".join(
                f"for {name} in 0..{bound}: " for name, bound in condition.loops
            )
            lines.append(f"  {scope}{keyword} {condition.predicate}")
    lines.append("}")
    return "\n".join(lines)
