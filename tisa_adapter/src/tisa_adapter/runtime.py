"""Compiler-independent schedule selection and synchronous execution."""

import importlib.util
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import tisa
from tisa.contracts.definition import ContractDefinition
from tisa.schedules.definition import ScheduleDefinition
from tisa.schedules.evaluation import ScheduleNotApplicable
from tisa.verifier import VerificationInconclusive


def load_module(path: str | Path) -> ModuleType:
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(
        f"tisa_generated_{path.stem}_{abs(hash(str(path)))}", path
    )
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def contract_for_record(contracts: ModuleType, record: dict) -> ContractDefinition:
    name = record["name"]
    contract = getattr(contracts, name, None)
    if not isinstance(contract, ContractDefinition) or contract.name != record["contract"]:
        raise ValueError(f"{name}: contract does not match the registered pattern")
    return contract


@dataclass(frozen=True)
class Kernel:
    """A TISA schedule with an optional in-process launcher."""

    schedule: ScheduleDefinition
    run: Callable[[list[np.ndarray]], np.ndarray] | None = None


Implementation = Callable[[ContractDefinition], Kernel | None]


class Bundle:
    def __init__(
        self,
        directory: str | Path,
        implementation: Implementation,
        *,
        records: list[dict],
    ) -> None:
        self.records = deepcopy(records)
        self.contracts = load_module(Path(directory) / "contracts.py")
        self.implementation = implementation
        self.report = []
        self.kernels = {}
        self.externals: dict[str, dict] = {}

    def select(self, record: dict) -> Kernel | None:
        name = record["name"]
        if name not in self.kernels:
            contract = contract_for_record(self.contracts, record)
            reason = None
            try:
                kernel = self.implementation(contract)
                if kernel is not None:
                    if kernel.schedule.contract != contract:
                        raise ValueError(
                            "implementation schedule has a different contract"
                        )
                    tisa.ScheduleVerifier().verify(kernel.schedule, shape={})
                else:
                    reason = "implementation has no applicable schedule"
            except (VerificationInconclusive, ScheduleNotApplicable) as error:
                kernel, reason = None, str(error)
            self.kernels[name] = kernel
            self.report.append(
                dict(
                    pattern=name,
                    contract=contract.name,
                    status="offloaded" if kernel else "fallback",
                    schedule=kernel.schedule.name if kernel else None,
                    inputs=[
                        dict(shape=n["shape"], dtype=n["dtype"])
                        for n in record["nodes"]
                        if n["op"] == "input"
                    ],
                    reason=reason,
                )
            )
        return self.kernels[name]

    def external_symbol(self, record: dict, separator: str) -> str:
        symbol = f"tisa{separator}{record['contract'].rsplit('.', 1)[-1]}"
        self.externals[symbol] = record
        return symbol

    def execute(self, record: dict, arrays: Sequence[np.ndarray]) -> np.ndarray:
        kernel = self.select(record)
        if kernel is None:
            raise RuntimeError("attempted to dispatch an unsupported region")
        if kernel.run is None:
            raise RuntimeError(
                "external kernel requires a vendor runtime implementation"
            )
        inputs = [n for n in record["nodes"] if n["op"] == "input"]
        if len(arrays) != len(inputs):
            raise ValueError("wrong input count")
        for array, spec in zip(arrays, inputs):
            if list(array.shape) != spec["shape"] or array.dtype != np.dtype(
                spec["dtype"]
            ):
                raise ValueError("kernel input shape or dtype mismatch")
        result = kernel.run([np.ascontiguousarray(a) for a in arrays])
        spec = record["nodes"][-1]
        if result.shape != tuple(spec["shape"]) or result.dtype != np.dtype(
            spec["dtype"]
        ):
            raise RuntimeError("implementation returned an invalid output tensor")
        return result
