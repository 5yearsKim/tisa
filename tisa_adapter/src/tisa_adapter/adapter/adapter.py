"""Generate compiler adapter modules and install their entry points."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory
from types import ModuleType

from ..graph import TensorGraph
from ..graph.records import compiler_pattern_records
from ..runtime import Bundle, contract_for_record


class Adapter(ABC):
    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        self.records = sorted(
            bundle.records,
            key=lambda record: -sum(node["op"] != "input" for node in record["nodes"]),
        )

    @classmethod
    def generate(
        cls,
        graphs: Iterable[TensorGraph],
        *,
        path: str | Path,
        contracts: ModuleType | None = None,
    ) -> Path:
        """Write a registration module, checking supplied contracts against its patterns."""
        records = compiler_pattern_records(graphs)
        if contracts is not None:
            for record in records:
                contract_for_record(contracts, record)
        source = (
            "from pathlib import Path\n\n"
            f"from {cls.__module__} import {cls.__name__}\n"
            "from tisa_adapter.runtime import Bundle\n\n"
            f"PATTERNS = {pformat(records, sort_dicts=False)}\n\n\n"
            "def install(implementation):\n"
            "    bundle = Bundle(Path(__file__).parent, implementation, records=PATTERNS)\n"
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
