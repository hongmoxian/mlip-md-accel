"""Measure one model and input in fresh processes, interleaving the three NVE routes."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


ATOM_COUNTS = {"water5184": 5184, "sto5000": 5000}
ORDERS = ("135", "351", "513", "531", "315", "153", "135", "531")
OOM = re.compile(
    "out of memory|cudaErrorMemoryAllocation|cudaErrorOutOfMemory|CUBLAS_STATUS_ALLOC_FAILED|"
    "CUDA_ERROR_OUT_OF_MEMORY|OutOfMemoryError|Kokkos failed to allocate|cudaMalloc[^\n]*failed.*memory",
    re.IGNORECASE,
)


def load_runner(root):
    spec = importlib.util.spec_from_file_location("lmp_runner", root / "checkout/lammps/run.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def native_input(root, case, size, route, phase):
    runner = load_runner(root)
    data, species, *_ = runner.CASES[case]
    if route == 5:
        label = "water" if case == "water5184" else "oxide"
        compact = root / f"{label}-{size}.json"
        modules = root / f"mod-{label}-{size}-{os.environ['ARCH']}"
        paths = runner.modules_for(modules, compact, "C", False)
        script = runner.input_text(case, compact, paths, sampler="pair", warmup=16, steps=64)
        cmd = [os.environ["PAIR5"], "-k", "on", "g", "1", "-sf", "kk",
               "-pk", "kokkos", "neigh", "half", "newton", "on"]
    else:
        fields = " ".join(f"c_cfg[{i}]" for i in range(1, 7))
        script = f"""units metal
atom_style atomic
atom_modify map array
boundary p p p
newton on
read_data "{data}"
pair_style ase54 0.65
pair_coeff * * "{os.environ['MODEL_PATH']}" {species}
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
timestep 0.0005
fix integrate all nve
compute cfg all pressure NULL pair
fix sample all ave/time 1 1 1 c_thermo_pe {fields}
thermo_style custom step atoms pe {fields}
thermo_modify norm no format float %.17g
thermo 1000000
run 16 post no
run 64 pre no post yes
clear
"""
        cmd = [os.environ["PAIR3"]]
    if phase == "check":
        script = script[:script.index("run 16 post no")] + """run 0
write_dump all custom start.dump id fx fy fz modify sort id format float %.17g
clear
"""
    return script, [*cmd, "-in", "input", "-log", "none"]


def parse_native(work, log, phase, atoms, route):
    if route == 5:
        if "XL_PACKED_ROWS" not in log:
            raise ValueError("The executable did not activate shared spline rows")
        if phase == "time" and not re.search(
            r"MLIP flat-edge geometry total: [1-9]\d* builds, [1-9]\d* coordinate refreshes", log
        ):
            raise ValueError("Missing XL edge refreshes")
    step = 0 if phase == "check" else 80
    thermo = re.findall(rf"^\s*{step}\s+{atoms}\s+([^\n]+)$", log, re.M)
    values = np.fromstring(thermo[-1], sep=" ")
    if values.size != 7 or not np.isfinite(values).all():
        raise ValueError("Invalid pair energy or configurational pressure")
    if phase == "check":
        dump = np.loadtxt(work / "start.dump", skiprows=9)
        np.testing.assert_array_equal(dump[:, 0], np.arange(1, atoms + 1))
        stress = -values[[1, 2, 3, 6, 5, 4]] / 1.6021765e6
        np.savez(work / "start.npz", e=values[0], f=dump[:, 1:4], s=stress)
        return None
    elapsed, = re.findall(rf"Loop time of (\S+) on 1 procs for 64 steps with {atoms} atoms", log)
    return 1000 * float(elapsed) / 64


def run_with_memory(cmd, work):
    with (work / "screen").open("w") as log, (work / "nvml.csv").open("w") as trace:
        process = subprocess.Popen(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT)
        sampler = subprocess.Popen(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
             "--format=csv,noheader,nounits", "-lms", "50"],
            stdout=trace, stderr=subprocess.DEVNULL,
        )
        try:
            code = process.wait()
        finally:
            sampler.terminate()
            sampler.wait()
    samples = []
    with (work / "nvml.csv").open() as f:
        for fields in csv.reader(f):
            if len(fields) == 3 and fields[1].strip() == str(process.pid) and fields[2].strip().isdigit():
                samples.append((fields[0].strip(), int(fields[2])))
    return dict(pid=process.pid, rc=code, samples=len(samples),
                gpu_uuid=samples[0][0] if samples else None,
                peak_MiB=max((memory for _, memory in samples), default=None))


def check_frame(work, reference, n):
    with np.load(reference) as ref, np.load(work / "start.npz") as current:
        e = abs(float(current["e"]) - float(ref["e"])) / n
        f = float(np.max(np.abs(current["f"] - ref["f"])))
        s = float(np.max(np.abs(current["s"] - ref["s"])))
    if not (e < 2e-7 and f < 3e-6 and s < 1e-7):
        raise ValueError(f"Initial energy, force or stress tolerance exceeded: {e}, {f}, {s}")
    return dict(dE_eV_atom=e, dF_eV_A=f, dS_eV_A3=s)


def trial(root, group, case, size, route, phase, window):
    work = group / f"{phase}-{window}-{route}"
    work.mkdir(exist_ok=True)
    saved = work / "result.json"
    if saved.exists():
        previous = json.loads(saved.read_text())
        if previous["status"] in ("ok", "OOM"):
            return previous
    if route == 1:
        data = root / f"checkout/paper/benchmarks/lammps/inputs/{case}.data"
        cmd = [sys.executable, str(Path(__file__).with_name("official.py").resolve()), str(data),
               os.environ["MODEL_PATH"], phase]
    else:
        script, cmd = native_input(root, case, size, route, phase)
        (work / "input").write_text(script)
    result = dict(case=case, model=size, route=route, phase=phase, window=window, job=os.getenv("SLURM_JOB_ID"))
    result.update(run_with_memory(cmd, work))
    log = (work / "screen").read_text(errors="replace")
    if result["rc"]:
        oom = OOM.search(log)
        result.update(status="OOM" if oom else "error", reason=oom.group() if oom else log[-900:])
    else:
        try:
            if route == 1:
                ms = float(re.findall(r"^BENCH_MS (\S+)$", log, re.M)[-1]) if phase == "time" else None
            else:
                ms = parse_native(work, log, phase, ATOM_COUNTS[case], route)
            if ms is not None and not (np.isfinite(ms) and ms > 0):
                raise ValueError("Invalid window time")
            result["ms_per_step"] = ms
            if phase == "check":
                result.update(check_frame(work, root / f"ref-{case}-{size}.npz", ATOM_COUNTS[case]))
            if not result["samples"]:
                raise ValueError("Missing NVML measurements for benchmark PID")
            result["status"] = "ok"
        except (IndexError, ValueError, AssertionError, OSError) as exc:
            result.update(status="error", reason=repr(exc))
    pending = saved.with_suffix(".tmp")
    pending.write_text(json.dumps(result, allow_nan=False))
    pending.replace(saved)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=ATOM_COUNTS)
    parser.add_argument("size", choices=("small", "medium"))
    args = parser.parse_args()
    root = Path.cwd()
    group = root / f"{os.environ['ARCH']}-{args.case}-{args.size}"
    group.mkdir(exist_ok=True)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv"], text=True
    )
    (group / "gpu.txt").write_text(gpu)

    def run(route, phase, window):
        return trial(root, group, args.case, args.size, route, phase, window)["status"]

    active = {r for r in (1, 3, 5) if run(r, "check", 0) == "ok"}
    for i, order in enumerate(ORDERS, 1):
        for route in map(int, order):
            if route in active and run(route, "time", i) != "ok":
                active.remove(route)


if __name__ == "__main__":
    main()
