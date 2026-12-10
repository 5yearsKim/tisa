"""TVM Relax BYOC adapter for TISA's native integer matmul ABI."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Template

from tvm import ir, relax, tirx
from tvm.relax.backend.patterns import make_matmul_pattern
from tvm_ffi import get_global_func, register_global_func

from tisa import i8, i32
from tisa.contracts.definition import ContractDefinition
from tisa.hardwares.cost import Target
from tisa.schedule_selection import ScheduleSelector
from tisa.schedules.definition import ScheduleDefinition
from tisa.utils import validate_identifier

CODEGEN = "tisa_matmul"


@dataclass(frozen=True)
class NativeMatmulBackend:
    """Select schedules and export link inputs for the native matmul ABI.

    Set contract when the target defines its own signed i8 to i32 matmul.
    By default the adapter selects the portable matmul contract.

    The export hook receives the selected schedule, its concrete shape, the
    output directory, and the required symbol name. The emitted link inputs
    must provide a synchronous C function with two dense signed i8 inputs
    and a separate dense signed i32 output, all accessible from the host.
    """

    name: str
    target: Target
    export: Callable[
        [ScheduleDefinition, Mapping[str, int], Path, str], tuple[Path, ...]
    ]
    contract: ContractDefinition | None = None

    def __post_init__(self) -> None:
        validate_identifier(self.name)


def _export_matmul(
    schedule: ScheduleDefinition, shape: Mapping[str, int], directory: Path, symbol: str
) -> tuple[Path, ...]:
    path = directory / f"{symbol}.c"
    schedule.export(path, shape=shape, symbol=symbol)
    return (path,)


def make_backend() -> NativeMatmulBackend:
    from gemmini.contract import matmul
    from gemmini.hardware_mapping import chip, gemmini, gemmini_timing, mapping

    gemmini_hw = gemmini.map_hardware(chip, mapping=mapping, timing=gemmini_timing)
    return NativeMatmulBackend("gemmini", gemmini_hw, _export_matmul, contract=matmul)


def _resolve_backend(backend):
    if backend is not None:
        return backend
    return make_backend()


def _matmul_contract(backend):
    contract = getattr(backend, "contract", None)
    if contract is None:
        from tisa.contracts.library.matmul import matmul

        return matmul
    return contract


def _matrix_shape(info, dtype):
    if not isinstance(info, relax.TensorType):
        return "expected a tensor"
    if info.dtype is None or str(info.dtype.dtype) != dtype:
        return f"expected {dtype} elements"
    if info.vdevice is not None and info.vdevice.target.kind.name != "llvm":
        return "expected a CPU tensor"
    if not isinstance(info.shape, relax.ShapeExpr) or not all(
        isinstance(dim, tirx.IntImm) for dim in info.shape.values
    ):
        return "requires static dimensions"
    if len(info.shape.values) != 2 or any(int(dim) <= 0 for dim in info.shape.values):
        return "expected a nonempty rank-two matrix"
    return tuple(map(int, info.shape.values))


def _dimensions(lhs, rhs, output):
    a, b, c = (_matrix_shape(lhs, "int8"), _matrix_shape(rhs, "int8"),
               _matrix_shape(output, "int32"))
    for label, shape in (("left input", a), ("right input", b), ("output", c)):
        if isinstance(shape, str):
            return f"{label} {shape}"
    if a[1] != b[0] or c != (a[0], b[1]):
        return "incompatible matmul dimensions"
    return a[0], a[1], b[1]


def _function_dimensions(function):
    if len(function.params) == 2:
        lhs, rhs = function.params
        dims = _dimensions(lhs.ty, rhs.ty, function.ret_ty)
        if not isinstance(dims, str):
            return dims
    raise ValueError("expected a static signed i8 matmul with an i32 result")


def _shape(dims):
    return dict(zip(("M", "K", "N"), dims, strict=True))


def _is_partition(function):
    return (isinstance(function, relax.Function) and function.attrs is not None
            and function.attrs.get("Codegen") == CODEGEN)


def _kernel(function):
    dims = _function_dimensions(function)
    backend = validate_identifier(str(function.attrs["tisa_backend"]))
    schedule = validate_identifier(str(function.attrs["tisa_schedule"]))
    dimensions = "_".join(map(str, dims))
    return f"tisa_{backend}_{schedule}_{dimensions}", schedule, dims


def _partition(mod, backend, decisions=None):
    selections = {}

    def supports(context):
        expr = context.annotated_expr
        lhs, rhs, root = expr["lhs"], expr["rhs"], expr["root"]
        dims = _dimensions(lhs.ty, rhs.ty, root.ty)
        if isinstance(dims, str) or lhs.same_as(rhs):
            if decisions is not None:
                reason = dims if isinstance(dims, str) else "both inputs refer to the same value"
                decisions[root] = {"status": "fallback", "reason": reason}
            return False

        if dims not in selections:
            contract = _matmul_contract(backend)
            candidates = tuple(
                schedule
                for schedule in backend.target.schedules(contract)
                if tuple(tensor.layout.dtype for tensor in schedule.contract.inputs) == (i8, i8)
                and tuple(tensor.layout.dtype for tensor in schedule.contract.outputs) == (i32,)
            )
            selections[dims] = ScheduleSelector.select(
                backend.target, contract, candidates, shape=_shape(dims)
            )
        result = selections[dims]
        winner = result.winner
        if decisions is not None:
            decisions[root] = {
                "status": "offloaded" if winner else "fallback",
                "shape": _shape(dims),
                "schedule": winner.schedule.name if winner else None,
                "reason": None if winner else "no verified and priced schedule",
                "candidates": [
                    {
                        "schedule": item.schedule.name,
                        "status": item.status,
                        "reason": item.reason,
                        "cycles": item.estimate.cycles if item.estimate else None,
                    }
                    for item in result.candidates
                ],
            }
        return winner is not None

    pattern, annotations = make_matmul_pattern()
    mod = relax.transform.FuseOpsByPattern(
        [(f"{CODEGEN}.matmul", pattern, annotations, supports)],
        bind_constants=False,
        annotate_codegen=True,
    )(mod)
    for global_var, function in list(mod.functions.items()):
        if _is_partition(function) and function.attrs.get("tisa_backend") is None:
            selection = selections[_function_dimensions(function)]
            function = function.with_attr("tisa_schedule", selection.winner.schedule.name)
            mod.update_func(global_var, function.with_attr("tisa_backend", backend.name))
    return mod


def partition(mod, *, backend=None):
    """Offload static signed i8 matmuls with eligible TISA schedules."""
    return _partition(mod, _resolve_backend(backend))


def partition_with_report(mod, *, backend=None):
    """Partition the module and report the outcome of each Relax matmul."""
    backend = _resolve_backend(backend)
    calls = []
    matmul_op = ir.Op.get("relax.matmul")
    for global_var, function in mod.functions.items():
        if not isinstance(function, relax.Function) or _is_partition(function):
            continue
        function_calls = []

        def visit(expr):
            if isinstance(expr, relax.Call) and expr.op.same_as(matmul_op):
                function_calls.append(expr)

        relax.analysis.post_order_visit(function.body, visit)
        calls.extend((str(global_var.name_hint), i, call)
                     for i, call in enumerate(function_calls, 1))

    decisions = {}
    partitioned = _partition(mod, backend, decisions)
    report = []
    for function, index, call in calls:
        decision = decisions.get(call)
        if decision is None:
            decision = {"status": "fallback", "reason": "not matched by the TVM BYOC pattern"}
        report.append({"function": function, "matmul": index, "backend": backend.name, **decision})
    return partitioned, report


def emit_kernels(mod, directory, *, backend=None):
    """Export the vendor's link inputs for a partitioned module."""
    backend = _resolve_backend(backend)
    directory = Path(directory)
    schedules = {schedule.name: schedule for schedule in backend.target.schedules(_matmul_contract(backend))}
    artifacts = {}
    for function in mod.functions.values():
        if not _is_partition(function):
            continue
        expected_backend = str(function.attrs["tisa_backend"])
        if expected_backend != backend.name:
            raise ValueError(f"partition expects backend {expected_backend!r}")
        symbol, schedule, dims = _kernel(function)
        if symbol not in artifacts:
            if schedule not in schedules:
                raise ValueError(f"backend {backend.name!r} has no schedule {schedule!r}")
            paths = backend.export(schedules[schedule], _shape(dims), directory, symbol)
            if not paths or any(not path.is_file() for path in paths):
                raise ValueError(f"backend {backend.name!r} did not export link inputs for {symbol}")
            artifacts[symbol] = paths
    return tuple(dict.fromkeys(path for paths in artifacts.values() for path in paths))


@register_global_func(f"relax.ext.{CODEGEN}")
def _compile(functions, _options, _constant_names):
    template = Template(
        files(__package__).joinpath("native", "packed_matmul.cc.in").read_text(encoding="utf-8")
    )
    c_module = get_global_func("runtime.CSourceModuleCreate")
    modules = []
    for function in functions:
        symbol = validate_identifier(str(function.attrs["global_symbol"]))
        kernel, _, (m, k, n) = _kernel(function)
        source = template.substitute(symbol=symbol, kernel=kernel, m=m, k=k, n=n)
        modules.append(c_module(source, "cc", [symbol], []))
    return modules


def lower(mod):
    return relax.transform.RunCodegen({})(mod)
