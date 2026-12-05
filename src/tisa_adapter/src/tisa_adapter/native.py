"""Vendor entry point for a synchronous native matmul kernel."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from tisa.hardwares.cost import Target
from tisa.schedules.definition import ScheduleDefinition
from tisa.utils import validate_identifier


@dataclass(frozen=True)
class NativeMatmulBackend:
    """Select schedules and export link inputs for the native matmul ABI.

    The export hook receives the selected schedule, its concrete shape, the
    output directory, and the required symbol name. The emitted link inputs
    must provide a synchronous C function with two dense signed i8 inputs
    and a separate dense signed i32 output, all accessible from the host.
    """

    name: str
    target: Target
    export: Callable[
        [ScheduleDefinition, Mapping[str, int], Path, str], tuple[Path, ...]
    ]

    def __post_init__(self) -> None:
        validate_identifier(self.name)
