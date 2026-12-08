"""Install generated patterns in TVM Relax."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..adapter import Adapter

if TYPE_CHECKING:
    import tvm


class TVMAdapter(Adapter):
    def install(self) -> Callable[[tvm.IRModule], tvm.IRModule]:
        from .partition import create_partition

        return create_partition(self.bundle, self.records)
