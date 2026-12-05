"""Identifiers used in TISA definitions."""

import re


def validate_identifier(name: str) -> str:
    """Return the name if it has valid TISA identifier syntax."""
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name):
        raise ValueError(f"invalid TISA identifier: {name!r}")
    return name
