"""Generate compiler adapter modules and install their entry points."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory

from ..graph import TensorGraph
from ..graph.records import compiler_pattern_records
from ..runtime import Bundle


class Adapter(ABC):
    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        self.records = sorted(
            bundle.records,
            key=lambda record: -sum(node["op"] != "input" for node in record["nodes"]),
        )

    @classmethod
    def generate(cls, graphs: Iterable[TensorGraph], *, path: str | Path) -> Path:
        """Write a registration module containing the supplied concrete patterns."""
        records = compiler_pattern_records(graphs)
        source = (
            "from pathlib import Path\n\n"
            f"from {cls.__module__} import {cls.__name__}\n"
            "from tisa_integrations.runtime import Bundle\n\n"
            f"PATTERNS = {pformat(records, sort_dicts=False)}\n\n\n"
            "def install(vendor):\n"
            "    bundle = Bundle(Path(__file__).parent, vendor, records=PATTERNS)\n"
            f"    return {cls.__name__}(bundle).install()\n"
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            temporary.write_text(source, encoding="utf-8")
            temporary.replace(path)
        return path

    @abstractmethod
    def install(self) -> Callable[..., object]:
        """Return the compiler's native entry point."""
