"""Write Python ISA definitions for the native TISA tools."""

import os
from pathlib import Path

from .dimensions import format_dimension
from .schedules.definition import Invocation, Local, Loop, Overwrite
from .state_layout import get_state_fields


def _format_field_type(dtype, shape):
    if shape is None:
        return dtype
    if len(shape) == 1:
        return f"{dtype}[{shape[0]}]"
    rows, columns = shape[-2:]
    count = shape[0] if len(shape) == 3 else 1
    return f"Tile<{dtype}, {rows}, {columns}>[{count}]"


def _format_instruction(definition):
    operands = ", ".join(
        f"{name}: {width.value}" for name, width in definition.operands.items()
    )
    writes = "writes within" if definition.writes_within else "writes"
    lines = [
        f"  instruction {definition.name}({operands}) {{",
        "    requires " + " && ".join(definition.predicates),
        "    reads " + (", ".join(definition.reads) or "none"),
        f"    {writes} " + (", ".join(definition.writes) or "none"),
        *(f"    ensures {target} = {value}" for target, value in definition.equations),
        "  }",
    ]
    return "\n".join(lines)


def write_isa(isa, path):
    path = Path(path)
    if not isa._instructions:
        raise ValueError("ISA has no instructions")
    state = isa.state
    if state is None:
        raise ValueError("declare at least one state field")
    if isinstance(state, type):
        field_lines = "\n".join(
            f"    {name}: {_format_field_type(layout.dtype, layout.shape)}"
            for name, layout in get_state_fields(state).items()
        )
        header = f"isa {isa.name} {{\n  state {{\n{field_lines}\n  }}"
    else:
        relative = os.path.relpath(state, path.parent.resolve())
        if path.resolve() == state:
            raise ValueError("output would overwrite the state file")
        if any(character in relative for character in '"\r\n'):
            raise ValueError("state path cannot be represented as a TISA import")
        header = f'import state from "{relative}"\n\nisa {isa.name} with state {{'
    body = "\n\n".join(_format_instruction(item) for item in isa._instructions.values())
    path.write_text(f"{header}\n\n{body}\n}}\n")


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


def _format_schedule_body(statements, indent):
    for statement in statements:
        if isinstance(statement, Local):
            yield f"{indent}let {statement.name} = {statement.value}"
        elif isinstance(statement, Invocation):
            yield f"{indent}>> {statement.name}({', '.join(statement.operands)})"
        elif isinstance(statement, Overwrite):
            yield f"{indent}may_overwrite {', '.join(statement.locations)}"
        elif isinstance(statement, Loop):
            step = f" step {statement.step}" if statement.step is not None else ""
            yield f"{indent}for {statement.index} in {statement.start}..{statement.stop}{step} {{"
            yield from _format_schedule_body(statement.body, indent + "  ")
            yield f"{indent}}}"


def write_schedule(schedule, path):
    """Write a native schedule module and its sibling ISA file."""
    path = Path(path)
    isa_path = path.with_name(f"{path.stem}.isa.tisa")
    if any(character in isa_path.name for character in '"\r\n'):
        raise ValueError("ISA path cannot be represented as a TISA import")
    write_isa(schedule.isa, isa_path)
    goal = schedule.goal
    lines = [
        f'import isa {schedule.isa.name} from "{isa_path.name}"',
        "",
        format_goal(goal),
        "",
        f"schedule {schedule.name} implements {goal.name} {{",
        *(
            f"  {placement.kind} {', '.join(placement.tensors)} in ${placement.bank}"
            for placement in schedule.placements
        ),
        *_format_schedule_body(schedule.body, "  "),
        "}",
    ]
    path.write_text("\n".join(lines) + "\n")
