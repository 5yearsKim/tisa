"""Generate a Torch or TVM adapter for the demo's portable contracts."""

import argparse
from pathlib import Path

from tisa_adapter import TensorGraph, load_module
from tisa_adapter.adapter.torch import TorchAdapter
from tisa_adapter.adapter.tvm import TVMAdapter

from .generate_contract import DEFAULT_WORK_DIR, PATTERNS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", choices=("torch", "tvm"), required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    contracts_path = args.work_dir / "contracts.py"
    if not contracts_path.is_file():
        parser.error(f"{contracts_path} is missing. Run generate_contract first.")

    adapter = TorchAdapter if args.compiler == "torch" else TVMAdapter
    path = adapter.generate(
        (TensorGraph(pattern) for pattern in PATTERNS),
        path=args.work_dir / f"{args.compiler}_adapter.py",
        contracts=load_module(contracts_path),
    )
    print(f"Generated {path}")


if __name__ == "__main__":
    main()
