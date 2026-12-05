"""Commands used to describe schedule placement and storage effects."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from ..goals.definition import Tensor
    from ..states.definition import StateFieldType
    from ..states.location import Location


def place(*tensors: Tensor, in_bank: StateFieldType) -> NoReturn:
    raise RuntimeError("place is available inside @isa.schedule definitions")


def may_overwrite(*locations: Location | StateFieldType) -> NoReturn:
    raise RuntimeError("may_overwrite is available inside @isa.schedule definitions")


def base(tensor: Tensor) -> NoReturn:
    raise RuntimeError("base is available inside @isa.schedule definitions")
