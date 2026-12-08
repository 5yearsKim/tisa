"""Compatibility with TVM registrations emitted by earlier bundles."""

from collections.abc import Callable

from .adapter.tvm import TVMAdapter
from .runtime import Bundle


def integrate(bundle: Bundle) -> Callable[..., object]:
    return TVMAdapter(bundle).install()
