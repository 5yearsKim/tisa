"""Compatibility with Torch registrations emitted by earlier bundles."""

from collections.abc import Callable

from .adapter.torch import TorchAdapter
from .runtime import Bundle


def integrate(bundle: Bundle) -> Callable[..., object]:
    return TorchAdapter(bundle).install()
