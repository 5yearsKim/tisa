"""Discover and select kernels from a TISA target package."""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib

from . import matmul_host


REPO = Path(__file__).resolve().parents[3]
DEFAULT_TARGET = REPO / "examples" / "gemmini" / "tvm" / "targets" / "gemmini.toml"
DEFAULT_ABI = "matmul_host"
ADAPTERS = {DEFAULT_ABI: matmul_host}


@dataclass(frozen=True)
class TargetPackage:
    hardware: Path
    schedules: tuple[Path, ...]
    emitter: str
    abi: str = DEFAULT_ABI

    @classmethod
    def load(cls, manifest):
        path = Path(manifest).resolve()
        with path.open("rb") as source:
            config = tomllib.load(source)
        hardware = config.get("hardware")
        schedules = config.get("schedules")
        emitter = config.get("emitter")
        abi = config.get("abi", DEFAULT_ABI)
        if not isinstance(hardware, str) or not hardware:
            raise ValueError(f"{path}: hardware must name a TISA hardware profile")
        if not isinstance(schedules, list) or any(
            not isinstance(schedule, str) or not schedule for schedule in schedules
        ):
            raise ValueError(f"{path}: schedules must be a list of TISA module paths")
        if not isinstance(emitter, str) or not emitter:
            raise ValueError(f"{path}: emitter must name a TISA kernel emitter")
        if not isinstance(abi, str) or abi not in ADAPTERS:
            raise ValueError(f"{path}: unsupported TVM kernel ABI {abi!r}")
        return cls(
            (path.parent / hardware).resolve(),
            tuple((path.parent / schedule).resolve() for schedule in schedules),
            emitter,
            abi,
        )


@dataclass(frozen=True)
class Kernel:
    schedule: str
    cycles: str
    source: str
    format: str = "assembly"


def select_kernel(goal_file, goal, shape, package, checker=None):
    """Return the cheapest verified, exportable kernel, or None for a shape miss."""
    checker = Path(checker or REPO / "bazel-bin" / "tisa-check").resolve()
    if not checker.is_file():
        raise FileNotFoundError(f"{checker} is missing. Build //:tisa-check or pass its path.")
    with TemporaryDirectory(prefix="tisa-tvm-") as work:
        result = subprocess.run(
            [
                checker, "--index", Path(work) / "schedules.json",
                "--select", f"{goal_file}#{goal}",
                "--shape", ",".join(f"{name}={size}" for name, size in shape.items()),
                "--hardware", package.hardware, "--selection-json",
                "--emit-kernel", package.emitter,
                goal_file, *package.schedules,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"TISA selection failed for {goal} {shape}\n{result.stderr}")
    selection = json.loads(result.stdout)
    if selection["status"] == "unsupported":
        return None
    artifact = selection.get("kernel")
    if selection["status"] != "selected" or not artifact or not artifact["source"]:
        raise RuntimeError(f"TISA returned an invalid selection for {goal} {shape}")
    return Kernel(
        selection["schedule"], selection["cycles"], artifact["source"], artifact["format"]
    )
