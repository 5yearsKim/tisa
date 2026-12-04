"""Verify Python schedules with the native TISA checker."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .emit import write_schedule


def check(schedule, *, shape=None, checker="tisa-check"):
    """Verify a schedule for concrete dimensions and return the checker result."""
    shape = {} if shape is None else shape
    if shape.keys() != set(schedule.goal.dimensions):
        expected = ", ".join(schedule.goal.dimensions)
        raise ValueError(f"shape must provide exactly these goal dimensions: {expected}")
    if any(type(size) is not int for size in shape.values()):
        raise TypeError("shape values must be integers")

    with TemporaryDirectory(prefix="tisa-") as directory:
        path = Path(directory) / "schedule.tisa"
        write_schedule(schedule, path)
        command = [checker, path]
        if shape:
            dimensions = ",".join(f"{name}={shape[name]}" for name in schedule.goal.dimensions)
            command.extend(("--shape", dimensions))
        return subprocess.run(command, check=True, capture_output=True, text=True)
