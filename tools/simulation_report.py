"""Save TISA synthesis and optional simulation results as JSON."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from synthesis_goal import REFERENCE, build_reference, read_layout


BIN = Path(__file__).resolve().parents[1] / "bazel-bin"
NO_SEQUENCE = "no proved sequence within the two-instruction search"


def synthesize(workload, report, reference):
    generated = isinstance(workload["goal"], dict)
    assumptions = workload["goal"].get("assumptions", {}) if generated else {}
    result = subprocess.run(
        [
            BIN / "tisa-synthesize",
            workload["isa"],
            reference,
            *(f"--assume={bank}={value}" for bank, value in assumptions.items()),
            *(f"--instruction={name}" for name in workload.get("candidate_instructions", [])),
            *map(str, [] if generated else workload["operands"]),
            "--",
            *map(str, workload["operands"] if generated else []),
            *map(str, workload["immediates"]),
        ],
        capture_output=True,
        text=True,
    )
    diagnostics = result.stderr.splitlines()
    if result.returncode == 0:
        report["synthesis_status"] = "proved"
        sequence = []
        for line in result.stdout.splitlines():
            instruction, *operands = line.split()
            sequence.append(
                {"instruction": instruction, "operands": list(map(int, operands))}
            )
        report["synthesized_instructions"] = sequence
    elif result.returncode == 1 and diagnostics[-1:] == [NO_SEQUENCE]:
        report["synthesis_status"] = "no_proved_sequence"
    report["log"].append({
        "stage": "synthesis",
        "status": report["synthesis_status"],
        "exit_code": result.returncode,
        "diagnostics": diagnostics,
    })


def simulate_step(isa, state, invocation, entry, log):
    instruction = invocation["instruction"]
    operands = invocation["operands"]
    result = subprocess.run(
        [
            BIN / "tisa",
            isa,
            instruction,
            *map(str, operands),
            "--",
            *(f"{bank}={','.join(map(str, values))}" for bank, values in state.items()),
        ],
        capture_output=True,
        text=True,
    )
    log.append({
        **entry,
        "instruction": instruction,
        "operands": operands,
        "status": "ok" if result.returncode == 0 else "error",
        "exit_code": result.returncode,
        "diagnostics": result.stderr.splitlines(),
    })
    if result.returncode:
        return None
    updated = {}
    for line in result.stdout.splitlines():
        bank, values = line.split("=", 1)
        updated[bank] = list(map(int, values.split(","))) if values else []
    return updated


def format_output(state, selection):
    if selection is None:
        return {"banks": state}
    bank = state[selection["bank"]]
    indices = selection["indices"]
    if not indices or not indices[0]:
        raise ValueError("simulation output indices must form a nonempty matrix")
    cols = len(indices[0])
    if any(len(row) != cols for row in indices):
        raise ValueError("simulation output indices must form a rectangular matrix")
    if any(type(index) is not int or not 0 <= index < len(bank)
           for row in indices for index in row):
        raise ValueError("simulation output index is outside the selected bank")
    return {
        "dtype": selection["dtype"],
        "shape": [len(indices), cols],
        "matrix": [[bank[index] for index in row] for row in indices],
    }


def simulate(report, simulation, reference_path):
    workload = report["workload"]
    log = report["log"]
    manual = "instructions" in simulation
    sequence = simulation["instructions"] if manual else report["synthesized_instructions"]
    if sequence is None:
        log.append({"stage": "simulation", "status": "skipped", "reason": "no sequence"})
        return False

    initial = workload["initial_state"]
    generated = isinstance(workload["goal"], dict)
    if generated:
        for bank, value in workload["goal"].get("assumptions", {}).items():
            if initial.get(bank) != [value]:
                log.append({
                    "stage": "simulation",
                    "status": "error",
                    "reason": f"initial state must have {bank}={value}",
                })
                return False
    reference = simulate_step(
        reference_path,
        initial,
        {"instruction": REFERENCE if generated else workload["goal_instruction"],
         "operands": [] if generated else workload["operands"]},
        {"stage": "reference"},
        log,
    )
    if reference is None:
        return False

    state = initial
    source = "manual" if manual else "synthesized"
    for step, invocation in enumerate(sequence, 1):
        state = simulate_step(
            workload["isa"],
            state,
            invocation,
            {"stage": "simulation", "step": step, "source": source},
            log,
        )
        if state is None:
            return False

    selection = simulation.get("output")
    output = format_output(state, selection)
    matches_reference = output == format_output(reference, selection)
    report["final_output"] = {**output, "matches_reference": matches_reference}
    log.append({
        "stage": "simulation",
        "status": "ok" if matches_reference else "reference_mismatch",
        "source": source,
        "scope": "selected_output" if selection else "state",
    })
    return matches_reference


def generate_report(specification):
    workload = dict(specification["workload"])
    workload.setdefault("operands", [])
    workload.setdefault("immediates", [])
    simulation = specification.get("simulation")
    generated = isinstance(workload["goal"], dict)
    zero_initialize = simulation is not None and simulation.get("zero_initialize")
    banks = read_layout(BIN / "tisa-synthesize", workload["isa"]) if generated or zero_initialize else {}
    if simulation is not None:
        initial = simulation["initial_state"]
        if zero_initialize:
            zeros = {name: [0] * bank.element_count for name, bank in banks.items()}
            initial = {**zeros, **initial}
        workload["initial_state"] = initial
    report = {
        "workload": workload,
        "synthesis_status": "error",
        "synthesized_instructions": None,
        "log": [],
        "final_output": None,
    }
    if generated:
        with tempfile.TemporaryDirectory(prefix="tisa-goal-") as directory:
            path = Path(directory) / "reference.tisa"
            path.write_text(build_reference(workload, banks), encoding="utf-8")
            success = run_report(report, simulation, path)
    else:
        success = run_report(report, simulation, workload["goal"])
    return report, success


def run_report(report, simulation, reference_path):
    synthesize(report["workload"], report, reference_path)
    status = report["synthesis_status"]
    if simulation is None:
        report["log"].append({"stage": "simulation", "status": "not_run"})
        return status == "proved"
    if status == "error":
        report["log"].append({"stage": "simulation", "status": "skipped", "reason": "synthesis error"})
        return False
    return simulate(report, simulation, reference_path)


def save_report(report, path):
    contents = json.dumps(report, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(contents)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification", type=Path, help="JSON run specification")
    parser.add_argument(
        "-o", "--output", type=Path, help="report path (default: outputs/<specification>.json)"
    )
    args = parser.parse_args()
    try:
        output = args.output or Path("outputs") / f"{args.specification.stem}.json"
        if output.resolve() == args.specification.resolve():
            raise ValueError("use a separate path for the report")
        specification = json.loads(args.specification.read_text(encoding="utf-8"))
        report, success = generate_report(specification)
        save_report(report, output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"simulation_report: {error}", file=sys.stderr)
        return 2
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
