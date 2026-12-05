"""Physical hardware resources and chip declarations."""

from .decorator import hardware
from .definition import MacArray, Memory

__all__ = ["MacArray", "Memory", "hardware"]
