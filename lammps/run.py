"""Time a complete native LAMMPS MD window on one GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper" / "benchmarks" / "lammps" / "inputs"
# Input file, LAMMPS type order, atom count, warmup and measured steps.
CASES = {
    "cu": (ROOT / "examples/cu.data", "Cu", 108, 5, 24),
    "au-water": (DATA / "au-water.data", "Au O H", 192, 5, 48),
    "water24": (DATA / "water24.data", "H O", 24, 16, 64),
    "sto40": (DATA / "sto40.data", "Sr Ti O", 40, 16, 64),
    "water648": (DATA / "water648.data", "O H", 648, 16, 64),
    "water5184": (DATA / "water5184.data", "O H", 5184, 16, 64),
    "sto625": (DATA / "sto625.data", "Sr Ti O", 625, 16, 64),
    "sto5000": (DATA / "sto5000.data", "Sr Ti O", 5000, 16, 64),
}


def onepass_manifest(directory):
    path = directory / "medium-onepass.json"
    return json.loads(path.read_text()) if path.exists() else {}


def modules_for(directory, model, route, cu, *, onepass=None):
    modified = route in "BC"
    modules = {"M1": "m1-upstream"}
    if cu:
        modules["M0"] = "m0-upstream"
    paths = {}
    if onepass is None:
        onepass = onepass_manifest(directory)
    if onepass:
        if cu or onepass["schema"] != 1 or onepass["dtype"] not in ("float32", "float64"):
            raise ValueError("Incompatible Medium one-pass bundle or case")
        if onepass["compact_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest():
            raise ValueError("Medium one-pass bundle was built for a different model")
        modules["R0"] = "r0-onepass" if modified else "r0-upstream"
        modules["R1"] = "r1-edgewarp8-l2-reg" if modified else "r1-upstream"
        for stage, name in modules.items():
            path = directory / (name + ".cubin")
            if hashlib.sha256(path.read_bytes()).hexdigest() != onepass["modules"][name]["cubin_sha256"]:
                raise ValueError(f"Medium one-pass checksum mismatch for {name}")
            paths[stage] = path
        return paths
    if modified and (directory / "spline-rows.json").is_file():
        from mace_md_lab.xl_rows import artifacts
        paths.update({key.upper(): path for key, path in artifacts(model, directory).items()})
    else:
        modules["R0"] = "r0-tilegrad" if modified else "r0-upstream"
        modules["R1"] = "r1-edgewarp8" if modified else "r1-upstream"
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    for stage, name in modules.items():
        path = directory / (name + ".cubin")
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["compact_sha256"] != model_hash or
                meta["cubin_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError(f"{name} does not match its manifest and compact export")
        paths[stage] = path
    return paths


@lru_cache(maxsize=8)
def has_pair_sampler(lmp):
    help_text = subprocess.run([lmp, "-help"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, check=True).stdout
    # LAMMPS appends an asterisk to styles registered through its plugin registry.
    return any(token.rstrip("*") == "xl/pair/observables" for token in help_text.split())


def input_text(case, model, paths, *, ensemble="nve", warmup=None, steps=None, sampler="standard", precision="float64"):
    data, symbols, _, default_warmup, default_steps = CASES[case]
    warmup = default_warmup if warmup is None else warmup
    steps = default_steps if steps is None else steps
    box_command = ""
    integrator = "nve/kk"
    if ensemble == "npt":
        # LAMMPS requires a triclinic box for shear degrees of freedom.
        if "xy xz yz" not in data.read_text():
            box_command = "change_box all triclinic\n"
        integrator = "npt temp 300 300 0.05 tri 1 1 0.5 tchain 3 pchain 3 mtk yes"
    velocity = ""
    if case in ("water24", "sto40"):
        velocity = "velocity all create 300 80931 mom yes rot no dist gaussian\n"
        if ensemble == "npt":
            integrator = "npt temp 300 300 0.1 tri 1.0 1.0 1.0"
    pair_style = {"float32": "symmetrix/mace/float32/kk", "float64": "symmetrix/mace/kk"}[precision]
    fp32 = precision == "float32"
    domain_mode = "mpi_message_passing" if fp32 else "no_domain_decomposition"
    r0_blocks = 3 if fp32 else 4
    options = [f'jit_device_artifact "{paths["R1"]}" jit_device_blocks_per_compute_unit 8',
               f'jit_r0_device_artifact "{paths["R0"]}" jit_r0_device_blocks_per_compute_unit {r0_blocks} jit_r0_device_schedule receiver-edge16']
    options.append(f'paper_speed_m1 "{paths["M1"]}"')
    if "M0" in paths:
        options.append(f'jit_m0_device_artifact "{paths["M0"]}" jit_m0_device_blocks_per_compute_unit 2 jit_m0_device_schedule chunk32')
    if sampler == "pair":
        sample = "fix sample all xl/pair/observables"
    elif sampler == "standard":
        sample = ("variable ep equal pe\n"
                  "fix sample all ave/time 1 1 1 v_ep c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]")
    else:
        raise ValueError(f"Unknown sampler {sampler}")
    return f"""units metal
atom_style atomic
atom_modify map array
boundary p p p
newton on
read_data "{data}"
{box_command}pair_style {pair_style} {domain_mode} streamed_edges direct profile speed {' '.join(options)}
pair_coeff * * "{model}" {symbols}
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
timestep 0.0005
{velocity}fix integrate all {integrator}
compute cfg all pressure NULL pair
thermo_style custom step atoms pe c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]
thermo_modify norm no format float %.17g
{sample}
thermo 1000000
run {warmup} post no
run {steps} pre no post yes
clear
"""


def measure(lmp, model, directory, case, route, *, ensemble="nve", warmup=None, steps=None, sampler="auto",
            reuse_changing_cell=False):
    _, _, atoms, _, default_steps = CASES[case]
    steps = default_steps if steps is None else steps
    flat = route in "CD" and (ensemble == "nve" or reuse_changing_cell)
    onepass = onepass_manifest(directory)
    paths = modules_for(directory, model, route, case == "cu", onepass=onepass)
    precision = onepass.get("dtype", "float64")
    if sampler == "auto":
        sampler = "pair" if (directory / "spline-rows.json").is_file() and has_pair_sampler(lmp) else "standard"
    env = dict(os.environ, OMP_NUM_THREADS="1", MLIP_LMP_FLAT_EDGE_REFRESH=str(int(flat)))
    if onepass:
        env["MLIP_XL_SPLINE_ROWS"] = "off"
    with tempfile.TemporaryDirectory() as work:
        script = Path(work) / "in.md"
        script.write_text(input_text(case, model, paths, ensemble=ensemble, warmup=warmup, steps=steps,
                                     sampler=sampler, precision=precision))
        result = subprocess.run([lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
                                 "neigh", "half", "newton", "on", "-in", str(script),
                                 "-log", "none"], cwd=work, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout
    if result.returncode:
        raise RuntimeError(log[-4000:])
    if (directory / "spline-rows.json").is_file() and route in "BC" and os.environ.get("MLIP_XL_SPLINE_ROWS") != "off":
        if "XL_PACKED_ROWS " not in log:
            raise ValueError("LAMMPS did not report the row-aware native core")
    plan = re.search(r"^MLIP_PAPER_SPEED (.+)$", log, re.M)
    flags = dict(item.split("=", 1) for item in plan[1].split()) if plan else {}
    expected = dict(plan="mh0-direct-speed", R0="generated", R0loader="device_module",
                    R1f="1", R1r="1", M1f="1", M1r="1")
    harmonics = ("y-only-direct-v1", "retained") if precision == "float32" else ("y-only-direct-v1",)
    if flags.get("harmonic") not in harmonics:
        raise ValueError("Unexpected XL harmonic storage policy")
    if any(flags.get(k) != v for k, v in expected.items()) or int(flags.get("R0launch", 0)) < 1:
        raise ValueError("LAMMPS did not activate the requested XL kernels")
    names = re.search(r"^MLIP_PAPER_MODULES (.+)$", log, re.M)
    wanted = " ".join(f"{k}={paths.get(k, '(automatic)')}" for k in ("R0", "R1", "M1", "M0"))
    if not names or names[1].strip() != wanted:
        raise ValueError("loaded modules differ from the requested route")
    refresh = re.findall(r"MLIP flat-edge geometry total: (\d+) builds, (\d+) coordinate refreshes", log)
    if (flat and (not refresh or min(map(int, refresh[-1])) < 1)) or (not flat and refresh):
        raise ValueError("unexpected edge refresh counters")
    loops = re.findall(r"Loop time of ([\deE.+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms", log)
    if not loops or tuple(map(int, loops[-1][1:])) != (1, steps, atoms):
        raise ValueError("timing window does not match the requested system")
    builds = int(re.findall(r"Neighbor list builds\s*=\s*(\d+)", log)[-1])
    return {"ms_per_step": 1000 * float(loops[-1][0]) / steps, "neighbor_rebuilds": builds,
            "sampler": sampler}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lmp", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--modules", type=Path, required=True)
    p.add_argument("--case", choices=CASES, default="cu")
    p.add_argument("--route", choices=("A", "B", "C", "matched"), default="C")
    p.add_argument("--ensemble", choices=("nve", "npt"), default="nve")
    p.add_argument("--reuse-changing-cell", action="store_true",
                   help="use the triclinic geometry patch for route C/D in NPT")
    p.add_argument("--sampler", choices=("auto", "pair", "standard"), default="auto",
                   help="use the pair tally collector when the row-aware executable provides it")
    p.add_argument("--warmup", type=int, help="number of untimed warmup steps")
    p.add_argument("--steps", type=int, help="number of measured MD steps")
    args = p.parse_args()
    if (args.warmup is not None and args.warmup < 1) or (args.steps is not None and args.steps < 1):
        p.error("--warmup and --steps must be positive")
    orders = [args.route]
    if args.route == "matched":
        orders = (["ABCD", "BCDA", "CDAB", "DABC", "DCBA", "ADCB", "BADC", "CBAD"]
                  if args.case in ("cu", "au-water") else
                  ["ABC", "CBA", "BCA", "ACB", "CAB", "BAC", "ABC", "CBA"])
    for window, order in enumerate(orders, start=1):
        for route in order:
            timing = measure(args.lmp.resolve(), args.model.resolve(), args.modules.resolve(), args.case, route,
                             ensemble=args.ensemble, warmup=args.warmup, steps=args.steps, sampler=args.sampler,
                             reuse_changing_cell=args.reuse_changing_cell)
            print(json.dumps(dict(case=args.case, ensemble=args.ensemble, window=window, route=route, **timing)), flush=True)


if __name__ == "__main__":
    main()
