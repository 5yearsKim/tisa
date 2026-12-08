"""Compiler-independent selection and synchronous vendor execution."""

import importlib.util
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

import tisa
from tisa.schedules.evaluation import ScheduleNotApplicable
from tisa.verifier.symbolic_execution import VerificationInconclusive


def load_module(path: str | Path) -> ModuleType:
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(
        f"tisa_generated_{path.stem}_{abs(hash(str(path)))}", path
    )
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


@dataclass
class Kernel:
    record: dict
    schedule: object
    run: object


class Bundle:
    def __init__(self, directory, vendor, *, records: list[dict] | None = None):
        self.directory = Path(directory)
        self.records = (
            json.loads((self.directory / "patterns.json").read_text())
            if records is None
            else deepcopy(records)
        )
        self.goals = load_module(self.directory / "goals.py")
        self.vendor = vendor
        self.report = []
        self.kernels = {}

    def select(self, record):
        name = record["name"]
        if name not in self.kernels:
            goal = getattr(self.goals, name)
            if goal.name != record["contract"]:
                raise ValueError(f"{name}: matcher and goal have different contracts")
            reason = None
            try:
                kernel = self.vendor.prepare(record, goal)
                if kernel is not None:
                    if kernel.schedule.goal != goal:
                        raise ValueError(
                            "vendor schedule has a different goal contract"
                        )
                    tisa.ScheduleVerifier().verify(kernel.schedule, shape={})
                else:
                    reason = "vendor has no applicable schedule"
            except (VerificationInconclusive, ScheduleNotApplicable) as error:
                kernel, reason = None, str(error)
            self.kernels[name] = kernel
            self.report.append(
                dict(
                    pattern=name,
                    goal=goal.name,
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

    def execute(self, record, arrays):
        kernel = self.select(record)
        if kernel is None:
            raise RuntimeError("attempted to dispatch an unsupported region")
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
            raise RuntimeError("vendor returned an invalid output tensor")
        return result
