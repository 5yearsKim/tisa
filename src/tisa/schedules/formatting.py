"""Print the loop structure of a schedule before instruction expansion."""

from collections.abc import Iterator

from ..tile_ir.views import Slot
from .definition import (
    Conditional,
    Invocation,
    Local,
    Loop,
    Overwrite,
    ScheduleDefinition,
    Statement,
    TileCall,
    UnrolledIterations,
    ViewBinding,
)


def format_schedule(schedule: ScheduleDefinition) -> str:
    return "\n".join(
        [f"schedule {schedule.name}:", *format_body(schedule.body, "    ")]
    )


def format_body(body: tuple[Statement, ...], indent: str) -> Iterator[str]:
    for statement in body:
        if isinstance(statement, Invocation):
            operands = ", ".join(map(str, statement.operands))
            yield f"{indent}{statement.name}({operands})"
        elif isinstance(statement, Local):
            yield f"{indent}{statement.name} = {statement.value}"
        elif isinstance(statement, Overwrite):
            locations = ", ".join(
                f"{location.bank.name}[{location.index}]"
                if isinstance(location, Slot)
                else location.name
                for location in statement.locations
            )
            yield f"{indent}may_overwrite({locations})"
        elif isinstance(statement, Loop):
            step = "" if statement.step is None else f", {statement.step}"
            iterable = f"range({statement.start}, {statement.stop}{step})"
            if statement.label is not None:
                iterable = f"tisa.named({iterable}, {statement.label!r})"
            yield f"{indent}for {statement.index} in {iterable}:"
            yield from format_body(statement.body, indent + "    ")
        elif isinstance(statement, UnrolledIterations):
            yield (
                f"{indent}unroll {statement.index} from {statement.start} to {statement.stop} "
                f"by {statement.step}, up to {statement.factor} iterations:"
            )
            yield from format_body(statement.body, indent + "    ")
        elif isinstance(statement, Conditional):
            yield f"{indent}if {statement.condition}:"
            yield from format_body(statement.when_true, indent + "    ")
            if statement.when_false:
                yield f"{indent}else:"
                yield from format_body(statement.when_false, indent + "    ")
        elif isinstance(statement, TileCall):
            yield f"{indent}{statement.text}"
        elif isinstance(statement, ViewBinding):
            yield f"{indent}{statement.name} = {statement.view}"
