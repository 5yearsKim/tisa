"""Build and run the TVM and TISA Gemmini sample on Chipyard."""

from importlib.resources import as_file, files
from pathlib import Path
import shutil
import subprocess
import tempfile


NATIVE_SOURCES = files(__package__).joinpath("native")
ARCH_FLAGS = ["-march=rv64gc", "-mabi=lp64d"]
BUILD_FLAGS = ["-O2", "-ffunction-sections", "-fdata-sections", *ARCH_FLAGS]
RV64_TARGET = {
    "kind": "llvm",
    "mtriple": "riscv64-unknown-linux-gnu",
    "mcpu": "generic-rv64",
    "mattr": ["+m", "+a", "+f", "+d", "+c"],
    "mabi": "lp64d",
}


def compile_kernel(compiler, sdk, work, source):
    kernel = work / f"{source.stem}.o"
    subprocess.run(
        [compiler, *BUILD_FLAGS, f"-I{work}", f"-I{sdk}", "-c", source, "-o", kernel],
        check=True,
    )
    return kernel


def build_model(shape, work):
    import tvm
    from tvm import relax

    from .backend import CODEGEN, emit_kernels, lower, partition
    from .model import make_graph

    mod = partition(make_graph(*shape))
    partitions = [
        func
        for func in mod.functions.values()
        if isinstance(func, relax.Function) and func.attrs.get("Codegen") == CODEGEN
    ]
    if len(partitions) != 1:
        raise RuntimeError(f"Expected one verified Gemmini partition for {shape}, found {len(partitions)}")
    partitioned = partitions[0]
    symbol = str(partitioned.attrs["global_symbol"])
    schedule = str(partitioned.attrs["tisa_schedule"])
    print(f"Offloaded Gemmini matmul {shape} using {schedule}", flush=True)
    kernels = emit_kernels(mod, work)
    executable = relax.build(lower(mod), target=tvm.target.Target(RV64_TARGET))
    return executable, f"-DGEMMINI_PACKED_MATMUL=__tvm_ffi_{symbol}", kernels


def build_conv2d_model(shape, work):
    import tvm
    from tvm import relax

    from .conv2d import offload_conv2d
    from .model import make_conv2d_graph

    mod, sources = offload_conv2d(make_conv2d_graph(*shape), work)
    if len(sources) != 1:
        raise RuntimeError(f"No verified Gemmini convolution for H,W,K={shape}")
    print(f"Offloaded Gemmini convolution {shape} using {sources[0].stem}", flush=True)
    executable = relax.build(mod, target=tvm.target.Target(RV64_TARGET))
    return executable, f"-DGEMMINI_PACKED_CONV=__tvm_ffi_invoke_{sources[0].stem}", sources


def run_simulator(simulator, elf, expected, timeout):
    result = subprocess.run(
        [simulator, "+permissive", "+max-cycles=1000000", f"+loadmem={elf}",
         "+permissive-off", elf],
        cwd=simulator.parent,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    print(result.stdout, end="")
    if result.returncode != 0 or expected not in result.stdout.splitlines():
        raise RuntimeError(f"Chipyard verification failed (exit {result.returncode})\n{result.stderr}")


def run(args):
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="tvm-gemmini-") as temp,
        as_file(NATIVE_SOURCES.joinpath("main.cc")) as driver,
    ):
        work = Path(temp)
        # Stage the simulator's parameters ahead of the SDK's default header.
        include = work / "include"
        include.mkdir()
        shutil.copyfile(args.params, include / "gemmini_params.h")
        link = [args.cxx, "-specs=htif.specs", *BUILD_FLAGS, "-Wl,--gc-sections"]
        elf = work / "sample.elf"
        if args.kernel_only:
            with as_file(NATIVE_SOURCES.joinpath("gemmini_matmul.c")) as source:
                kernel = compile_kernel(args.cc, args.gemmini_sdk, work, source)
            subprocess.run([*link, kernel, driver, "-o", elf], check=True)
            expected = "Gemmini matmul passed"
        else:
            from tvm_ffi.libinfo import include_paths

            build = build_conv2d_model if args.conv2d else build_model
            executable, define_symbol, sources = build(args.shape, work)
            kernels = [compile_kernel(args.cc, args.gemmini_sdk, work, source) for source in sources]
            dimensions = [f"-DGEMMINI_{dim}={size}" for dim, size in zip("HWK" if args.conv2d else "MKN", args.shape, strict=True)]

            includes = [f"-I{path}" for path in include_paths()]

            def link_model(path, objects, options=()):
                subprocess.run(
                    [*link, *options, *includes, define_symbol, *dimensions, *objects, *kernels, driver, "-o", path],
                    check=True,
                )

            executable.export_library(elf, fcompile=link_model)
            expected = "TVM Gemmini convolution passed" if args.conv2d else "TVM Gemmini matmul + ReLU passed"
        run_simulator(args.simulator, elf, expected, args.timeout)
        shutil.copyfile(elf, output)
    print(f"Verified ELF written to {output}")
