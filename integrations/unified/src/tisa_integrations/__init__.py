"""Generate TISA contracts and compiler adapters from typed Torch patterns."""

from .generate import generate, load_module
from .patterns import TensorSpec, pattern

__all__ = ["TensorSpec", "generate", "load_module", "pattern"]
