"""Print the loop structure of a schedule before instruction expansion."""

from collections.abc import Iterator

from .definition import (
    Invocation,
    Local,
    Loop,
    Overwrite,
    ScheduleDefinition,
    Statement,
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
            locations = ", ".join(location.name for location in statement.locations)
            yield f"{indent}may_overwrite({locations})"
        elif isinstance(statement, Loop):
            step = "" if statement.step is None else f", {statement.step}"
            iterable = f"range({statement.start}, {statement.stop}{step})"
            if statement.label is not None:
                iterable = f"tisa.named({iterable}, {statement.label!r})"
            yield f"{indent}for {statement.index} in {iterable}:"
            yield from format_body(statement.body, indent + "    ")
        else:
            yield (
                f"{indent}unroll {statement.index} from {statement.start} to {statement.stop} "
                f"by {statement.step}, up to {statement.factor} iterations:"
            )
            yield from format_body(statement.body, indent + "    ")
