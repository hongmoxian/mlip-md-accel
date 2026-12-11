"""Shared native runtime for the unified Medium implementation.

Production runs and ablation drivers use the same input generation, environment,
execution and activation checks. This module does not choose experiments or
launch configuration sweeps.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


@dataclass(frozen=True)
class Configuration:
    r0: str = "r0-tilegrad"
    r1: str = "r1-upstream"
    rows: str = "auto"
    reuse: int = 0
    cache: int = 0
    guard: int = 0
    flat: int = 1
    device_neighbors: int = 0
    profile: str = "speed"
    sampler: str = "pair"
    r1_blocks: int = 8
    r0_blocks: int = 0  # zero preserves the original precision-specific schedule


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def environment(config):
    env = dict(os.environ)
    # Inherited Graph settings must never turn a pre-Graph ablation into replay.
    for name in list(env):
        if name.startswith("STO_GRAPH"):
            del env[name]
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MLIP_XL_SPLINE_ROWS=config.rows, MLIP_REUSE_EV=str(config.reuse),
               MLIP_CACHE_DEVICE_PROPERTIES=str(config.cache), MLIP_PARALLEL_GUARD=str(config.guard),
               MLIP_LMP_FLAT_EDGE_REFRESH=str(config.flat), MLIP_DEVICE_GRAPH=str(config.device_neighbors),
               SYMMETRIX_JIT_POLICY="required")
    return env


def input_text(a, paths, config, *, audit=None, reference=None):
    if not 1 <= config.r1_blocks <= 64:
        raise ValueError("R1 blocks per compute unit must be between 1 and 64")
    style = "symmetrix/mace/float32/kk" if a.precision == "float32" else "symmetrix/mace/kk"
    if not 0 <= config.r0_blocks <= 32:
        raise ValueError("R0 blocks per compute unit must be zero (original) or between 1 and 32")
    r0_blocks = config.r0_blocks or (3 if a.precision == "float32" else 4)
    m1_option = f'paper_speed_m1 "{paths["m1-upstream"]}" ' if config.profile == "speed" else ""
    options = (
        f'jit_device_artifact "{paths[config.r1]}" jit_device_blocks_per_compute_unit {config.r1_blocks} '
        f'jit_r0_device_artifact "{paths[config.r0]}" jit_r0_device_blocks_per_compute_unit {r0_blocks} '
        f'jit_r0_device_schedule receiver-edge16 {m1_option}'
        f'jit_m0_device_artifact "{paths["m0-upstream"]}" jit_m0_device_blocks_per_compute_unit 2 '
        'jit_m0_device_schedule chunk32')
    sampler = ("fix sample all xl/pair/observables" if config.sampler == "pair" else
               "fix sample all ave/time 1 1 1 c_thermo_pe c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]")
    prefix = f'''units metal
atom_style atomic
atom_modify map array
boundary p p p
newton on
read_data "{a.data}"
pair_style {style} no_domain_decomposition streamed_edges direct profile {config.profile} {options}
pair_coeff * * "{a.model}" {a.symbols}
neighbor {a.skin} bin
neigh_modify every 1 delay 0 check yes
timestep 0.0005
velocity all scale 300.0
fix integrate all nve/kk
compute cfg all pressure NULL pair
{sampler}
thermo_style custom step atoms pe c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]
thermo_modify norm no format float %.17g
'''
    if audit:
        audit_every = getattr(a,"audit_every",20)
        prefix += f'''dump frames all custom {audit_every} "{audit}" id type x y z fx fy fz
dump_modify frames sort id format float %.17g
thermo {audit_every}
thermo_modify flush yes
'''
        return prefix + (f'rerun "{reference}" dump x y z box yes\nclear\n' if reference else 'run 100\nclear\n')
    windows = ""
    reset = getattr(a,"reset_between_windows",False)
    if reset:
        windows += ('run 0 post no\nwrite_dump all custom initial.dump id type x y z vx vy vz '
                    'modify sort id format float %.17g\n')
    for index in range(a.windows_per_process):
        if reset and index:
            windows += ('unfix sample\nread_dump initial.dump 0 x y z vx vy vz box yes\n'
                        'reset_timestep 0\n'+sampler+'\n')
        windows += f"run {a.warmup} post no\nrun {a.steps} pre no post yes\n"
    return prefix + f"thermo {getattr(a,'thermo_every',1000000)}\n" + windows + "clear\n"


def verify_log(log, config, paths):
    match = re.search(r"^MLIP_PAPER_SPEED (.+)$", log, re.M)
    if not match:
        raise ValueError("Missing execution-plan evidence")
    flags = dict(x.split("=",1) for x in match[1].split())
    required = dict(R0="generated",R0loader="device_module",R1f="1",R1r="1",M1f="1",M1r="1")
    if config.profile == "capacity":
        required.pop("M1f")
        required.pop("M1r")
    if any(flags.get(k) != v for k,v in required.items()) or int(flags.get("R0launch",0)) < 1:
        raise ValueError(f"Unexpected execution plan: {flags}")
    names = re.search(r"^MLIP_PAPER_MODULES (.+)$",log,re.M)
    wanted = dict(R0=str(paths[config.r0]),R1=str(paths[config.r1]),
                  M1=str(paths["m1-upstream"]) if config.profile == "speed" else "(automatic)",M0=str(paths["m0-upstream"]))
    if not names or dict(x.split("=",1) for x in names[1].split()) != wanted:
        raise ValueError("Requested module was not loaded")
    if config.rows == "auto" and "XL_PACKED_ROWS " not in log:
        raise ValueError("Missing spline-row ABI evidence")
    if config.device_neighbors and "MLIP_DEVICE_GRAPH nodes=" not in log:
        raise ValueError("GPU neighbor preparation was requested but did not activate")
    return flags


def execute(a, paths, name, config, folder, *, audit=False, reference=None):
    reuse = folder.exists() and getattr(a,"resume",False)
    folder.mkdir(parents=True,exist_ok=reuse)
    script = folder/"input"
    expected_input = input_text(a,paths,config,audit=folder/"frames.dump" if audit else None,reference=reference)
    if reuse and script.read_text() != expected_input:
        raise ValueError(f"Cannot resume changed input: {folder}")
    if not reuse:
        script.write_text(expected_input)
    env = environment(config)
    env["MLIP_GRAPH_REPLAY"] = "1" if getattr(a,"graph_replay",False) else "0"
    env["MLIP_MD_GRAPH"] = "1" if getattr(a,"md_graph",False) else "0"
    env["MLIP_MD_AUDIT"] = "1" if getattr(a,"md_audit",False) else "0"
    env["MLIP_GRAPH_AUDIT"] = "1" if audit and getattr(a,"graph_replay",False) else "0"
    env["MLIP_AUDIT_RERUN_SYNC"] = "1" if (audit and reference) or getattr(a,"reset_between_windows",False) else "0"
    overrides = {k:v for k,v in env.items() if k.startswith("MLIP_") or k == "SYMMETRIX_JIT_POLICY"}
    command = [str(a.lmp),"-k","on","g","1","-sf","kk","-pk","kokkos",
               "neigh","half","newton","on","-in",str(script),"-log","none"]
    if reuse:
        record = json.loads((folder/"record.json").read_text())
        if record["exit_code"] or record["command"] != command or record["environment"] != overrides:
            raise ValueError(f"Cannot resume failed or changed execution: {folder}")
    else:
        started = time.time()
        with (folder/"output.log").open("w") as stream:
            result = subprocess.run(command,cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT)
        record = dict(name=name,configuration=asdict(config),command=command,environment=overrides,
                      input_sha256=digest(script),elapsed_wall_s=time.time()-started,exit_code=result.returncode)
        (folder/"record.json").write_text(json.dumps(record,indent=2)+"\n")
    log = (folder/"output.log").read_text()
    if record["exit_code"]:
        raise RuntimeError(f"{folder}: LAMMPS exited {record['exit_code']}:\n{log[-2500:]}")
    record["execution"] = verify_log(log,config,paths)
    counters = re.findall(r"MLIP_GRAPH_STATS captures=(\d+) replays=(\d+) topology_builds=(\d+)",log)
    record["graph_replay"] = getattr(a,"graph_replay",False)
    record["md_graph"] = getattr(a,"md_graph",False)
    if record["graph_replay"]:
        if len(counters) != 1 or int(counters[0][1]) < 1:
            raise ValueError("CUDA Graph was requested but replay did not activate")
        record["graph_counts"] = dict(zip(("captures","replays","topology_builds"),map(int,counters[0])))
        if record["md_graph"]:
            integrated = re.findall(r"MLIP_GRAPH_STATS[^\n]* integrated=(\d+)",log)
            if len(integrated)!=1 or int(integrated[0]) < 1 or "scope=md" not in log:
                raise ValueError("MD Graph requested but force-clear/integration replay did not activate")
            record["graph_counts"]["integrated"] = int(integrated[0])
    elif any(int(c[0])+int(c[1]) for c in counters):
        raise ValueError("Unexpected Graph execution in a Graph-disabled run")
    rows = re.findall(r"XL_PACKED_ROWS r0=(\d+)/(\d+) r1=(\d+)/(\d+) saved_bytes=(\d+)",log)
    if rows:
        record["spline_rows"] = list(map(int,rows[-1]))
    refresh = re.findall(r"MLIP flat-edge geometry total: (\d+) builds, (\d+) coordinate refreshes",log)
    if config.flat and not refresh:
        raise ValueError("Missing inner-neighbor counters")
    if refresh:
        record["inner_builds"],record["geometry_refreshes"] = map(int,refresh[-1])
    if not audit:
        loops = re.findall(r"Loop time of ([\deE.+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms",log)
        if getattr(a,"reset_between_windows",False):
            if not loops or tuple(map(int,loops[0][1:])) != (1,0,a.atoms):
                raise ValueError("Missing initial-state setup")
            loops = loops[1:]
        # LAMMPS still prints a Loop line for `post no` warmup runs.
        if len(loops) != 2*a.windows_per_process:
            raise ValueError("Unexpected number of warmup/measurement windows")
        if any(tuple(map(int,row[1:])) != (1,a.warmup,a.atoms) for row in loops[::2]):
            raise ValueError("Warmup window/cardinality mismatch")
        loops = loops[1::2]
        if any(tuple(map(int,row[1:])) != (1,a.steps,a.atoms) for row in loops):
            raise ValueError("Timing window/cardinality mismatch")
        record["windows_ms"] = [1000*float(row[0])/a.steps for row in loops]
        record["ms_per_step"] = statistics.median(record["windows_ms"])
        record["us_per_atom_step"] = record["ms_per_step"]*1000/a.atoms
        record["neighbor_builds"] = int(re.findall(r"Neighbor list builds\s*=\s*(\d+)",log)[-1])
        pair = re.findall(r"^Pair\s*\|\s*[\deE.+-]+\s*\|\s*([\deE.+-]+)",log,re.M)
        if pair:
            record["pair_ms_per_step"] = 1000*float(pair[-1])/a.steps
    (folder/"record.json").write_text(json.dumps(record,indent=2)+"\n")
    return record
