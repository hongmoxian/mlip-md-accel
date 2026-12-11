"""Numerical qualification and paired, complete-step pre-Graph ablations.

Every configuration starts a fresh LAMMPS process. Audit forces are evaluated on
the same frozen frames, not on diverging trajectories. Throughput measurements
exclude audit dumps and GPU memory polling. No timing is accepted on fallback.
"""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess

from mace_md_lab.xl_unified import artifacts
from mace_md_lab.unified_runtime import Configuration, digest, environment, input_text, verify_log, execute


def configurations():
    base = Configuration()
    onepass = replace(base, r0="r0-onepass")
    kernels = replace(onepass, r0="r0-receiver", r1="r1-receiver-order")
    candidate = replace(kernels, reuse=1, cache=1, guard=1)
    result = {"control": base, "r0_onepass": onepass}
    for name in ("edgewarp8", "edgewarp8-l2", "edgewarp8-reg", "edgewarp8-l2-reg", "receiver", "receiver-order"):
        result["r1_" + name.replace("-", "_")] = replace(onepass, r1="r1-"+name)
    result.update(
        kernels=kernels, candidate=candidate,
        candidate_gpu=replace(candidate,device_neighbors=1),
        reduced_gpu=replace(candidate,device_neighbors=1,reuse=0),
        reduced_gpu_no_order=replace(candidate,device_neighbors=1,reuse=0,r1="r1-receiver"),
        without_inner_edges_gpu=replace(candidate,flat=0,device_neighbors=1),
        without_r0_onepass=replace(candidate,r0="r0-tilegrad-receiver"),
        without_r0_receiver=replace(candidate,r0="r0-onepass"),
        source_r1=replace(candidate,r1="r1-edgewarp8-l2-reg-order"),
        without_r1_order=replace(candidate,r1="r1-receiver"),
        dense=replace(candidate,rows="off"),
        without_ev_reuse=replace(candidate,reuse=0),
        without_device_cache=replace(candidate,cache=0),
        without_parallel_guard=replace(candidate,guard=0),
        without_inner_edges=replace(candidate,flat=0),
        standard_sampler=replace(candidate,sampler="standard"),
        capacity_host=replace(candidate,profile="capacity",r0="r0-onepass",r1="r1-edgewarp8-l2-reg"),
        capacity_device=replace(candidate,profile="capacity",device_neighbors=1,
                                r0="r0-onepass",r1="r1-edgewarp8-l2-reg"),
    )
    return result


def read_frames(path):
    import numpy as np
    frames = {}
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if lines[i] != "ITEM: TIMESTEP":
            raise ValueError("Unexpected dump header")
        step, atoms = int(lines[i+1]),int(lines[i+3])
        if lines[i+8] != "ITEM: ATOMS id type x y z fx fy fz":
            raise ValueError("Unexpected audit columns")
        frames[step] = np.array([[float(v) for v in line.split()] for line in lines[i+9:i+9+atoms]])
        i += 9+atoms
    return frames


def read_thermo(path):
    rows = {}
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) == 9 and values[0].isdigit() and values[1].isdigit():
            try:
                rows[int(values[0])] = [float(v) for v in values[2:]]
            except ValueError:
                continue
    return rows


def audit_error(reference, candidate, atoms):
    import numpy as np
    original, proposed = read_frames(reference/"frames.dump"),read_frames(candidate/"frames.dump")
    def box_lengths(path):
        with path.open() as stream:
            header = [next(stream).strip() for _ in range(8)]
        if header[4] != "ITEM: BOX BOUNDS pp pp pp":
            raise ValueError("Frozen-frame qualification currently requires an orthogonal periodic box")
        return np.array([float(line.split()[1])-float(line.split()[0]) for line in header[5:8]])
    lengths = box_lengths(reference/"frames.dump")
    if not np.allclose(lengths,box_lengths(candidate/"frames.dump"),rtol=0,atol=1.e-12):
        raise ValueError("Frozen-frame box mismatch")
    left, right = read_thermo(reference/"output.log"),read_thermo(candidate/"output.log")
    if set(original) != set(proposed) or len(original) < 3:
        raise ValueError("Frozen-frame coverage mismatch")
    result = dict(force_max_eV_A=0.,force_rms_eV_A=0.,energy_max_eV_atom=0.,pressure_max_bar=0.,frames=len(original))
    for step, before in original.items():
        after = proposed[step]
        if (not np.isfinite(before).all() or not np.isfinite(after).all()
                or not np.isfinite(left[step]).all() or not np.isfinite(right[step]).all()):
            raise ValueError("Non-finite coordinates, forces, energy or pressure in audit")
        if before.shape != after.shape or not np.array_equal(before[:,:2],after[:,:2]):
            raise ValueError("Audit atom identity mismatch")
        displacement = before[:,2:5]-after[:,2:5]
        displacement -= np.rint(displacement/lengths)*lengths
        if np.max(np.abs(displacement)) > 1.e-12:
            raise ValueError("Forces were not evaluated at the same coordinates")
        error = before[:,5:8]-after[:,5:8]
        result["force_max_eV_A"] = max(result["force_max_eV_A"],float(np.max(np.abs(error))))
        result["force_rms_eV_A"] = max(result["force_rms_eV_A"],float(np.sqrt(np.mean(error**2))))
        result["energy_max_eV_atom"] = max(result["energy_max_eV_atom"],abs(left[step][0]-right[step][0])/atoms)
        result["pressure_max_bar"] = max(result["pressure_max_bar"],float(np.max(np.abs(np.array(left[step][1:])-right[step][1:]))))
    result["passed"] = (result["force_max_eV_A"] <= 1.e-4 and result["energy_max_eV_atom"] <= 1.e-7
                         and result["pressure_max_bar"] <= .03)
    return result


def summarize(output):
    grouped = {}
    for p in (output/"timings").glob("*/record.json"):
        d = json.loads(p.read_text())
        if "ms_per_step" in d:
            grouped.setdefault(d["name"],[]).append(d)
    summary = {}
    for name, records in grouped.items():
        values = [v for x in records for v in x.get("windows_ms",[x["ms_per_step"]])]
        summary[name] = dict(median_ms=statistics.median(values),min_ms=min(values),max_ms=max(values),
                             median_us_per_atom=statistics.median(x["us_per_atom_step"] for x in records),
                             windows=len(values),processes=len(records),configuration=records[0]["configuration"])
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmp","model","modules","data","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--symbols",required=True)
    parser.add_argument("--atoms",type=int,required=True)
    parser.add_argument("--skin",type=float,default=.5)
    parser.add_argument("--warmup",type=int,default=100)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--windows-per-process",type=int,default=1,
                        help="exploratory screen may reuse one process; distinguish windows from independent processes")
    parser.add_argument("--reset-between-windows",action="store_true",
                        help="restore initial positions and velocities before every repeated warmup")
    parser.add_argument("--qualification",type=Path,help="reuse numerical audits of identical binary/model/modules/data/configurations")
    parser.add_argument("--only",nargs="+")
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--resume",action="store_true",help="resume identical successful runs; validate model, binary, GPU and inputs")
    parser.add_argument("--audit-reference",type=Path,help="existing full-grid reference directory containing frames.dump/output.log")
    parser.add_argument("--spline-points",type=int,help="explicit grid ablation; all other compact-model fields remain identical")
    a = parser.parse_args()
    for name in ("lmp","model","modules","data","output"):
        setattr(a,name,getattr(a,name).resolve())
    a.output.mkdir(parents=True,exist_ok=a.resume)
    native = json.loads((a.lmp.parent/"build.json").read_text())
    if native.get("graph_replay") is not False or native["executable_sha256"] != digest(a.lmp):
        raise ValueError("A checksum-verified pre-Graph executable is required")
    metadata,paths = artifacts(a.modules,a.model)
    original_model = a.model
    if a.spline_points:
        model = json.loads(a.model.read_text())
        if a.spline_points < 4:
            raise ValueError("Spline grid must have at least four points")
        model["compact_radial"]["num_spline_points"] = a.spline_points
        a.model = a.output/"grid-model.json"
        a.model.write_text(json.dumps(model,separators=(",",":"))+"\n")
    a.precision = metadata["dtype"]
    if a.precision != "float32":
        raise ValueError("Initial ablation thresholds are qualified for FP32 only")
    specs = configurations()
    if a.only:
        specs = {name:specs[name] for name in dict.fromkeys(["control",*a.only])}
    record = dict(schema=1,phase="pre-Graph",precision=a.precision,atoms=a.atoms,
                  model_sha256=digest(a.model),original_model_sha256=digest(original_model),
                  spline_points=json.loads(a.model.read_text())["compact_radial"]["num_spline_points"],
                  data_sha256=digest(a.data),executable_sha256=digest(a.lmp),
                  module_manifest_sha256=digest(a.modules/"unified.json"),skin=a.skin,
                  warmup=a.warmup,steps=a.steps,rounds=a.rounds,windows_per_process=a.windows_per_process,
                  reset_between_windows=a.reset_between_windows,
                  slurm_job=os.environ.get("SLURM_JOB_ID"),
                  gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv"],text=True))
    experiment = a.output/"experiment.json"
    if a.resume and experiment.exists():
        previous = json.loads(experiment.read_text())
        for key in ("precision","atoms","model_sha256","data_sha256","executable_sha256",
                    "module_manifest_sha256","skin","warmup","steps","rounds","windows_per_process","gpu"):
            if record[key] != previous[key]:
                raise ValueError(f"Cannot resume changed experiment field: {key}")
        previous.setdefault("continuations",[]).append(dict(slurm_job=record["slurm_job"],driver_sha256=digest(__file__)))
        record = previous
    else:
        record["driver_sha256"] = digest(__file__)
    experiment.write_text(json.dumps(record,indent=2)+"\n")
    if a.qualification:
        previous = json.loads((a.qualification/"experiment.json").read_text())
        for key in ("precision","atoms","model_sha256","data_sha256","executable_sha256","module_manifest_sha256","skin"):
            if record[key] != previous[key]:
                raise ValueError(f"Qualification has a different {key}")
        audits = json.loads((a.qualification/"audit.json").read_text())
        for name,config in specs.items():
            run = json.loads((a.qualification/"audit"/name/"record.json").read_text())
            if not audits[name]["passed"] or run["configuration"] != asdict(config) or run["exit_code"]:
                raise ValueError(f"No matching passed numerical audit: {name}")
        (a.output/"audit.json").write_text(json.dumps({k:audits[k] for k in specs},indent=2)+"\n")
        record["qualification"] = dict(path=str(a.qualification.resolve()),
                                       experiment_sha256=digest(a.qualification/"experiment.json"),
                                       audit_sha256=digest(a.qualification/"audit.json"))
        experiment.write_text(json.dumps(record,indent=2)+"\n")
    else:
        ref = a.output/"audit/reference"
        execute(a,paths,"control",specs["control"],ref,audit=True,
                reference=a.audit_reference.resolve()/"frames.dump" if a.audit_reference else None)
        if a.audit_reference:
            grid_error = audit_error(a.audit_reference.resolve(),ref,a.atoms)
            (a.output/"grid-audit.json").write_text(json.dumps(grid_error,indent=2)+"\n")
            if not grid_error["passed"]:
                raise ValueError("Grid approximation failed numerical qualification")
        audits = {}
        for name,config in specs.items():
            directory = a.output/"audit"/name
            execute(a,paths,name,config,directory,audit=True,reference=ref/"frames.dump")
            audits[name] = audit_error(ref,directory,a.atoms)
            (a.output/"audit.json").write_text(json.dumps(audits,indent=2)+"\n")
            print("AUDIT",name,json.dumps(audits[name]),flush=True)
            if not audits[name]["passed"]:
                raise ValueError(f"Numerical audit failed for {name}; throughput run withheld")
    if a.audit_only:
        return
    for repeat in range(a.rounds):
        order = list(specs)
        random.Random(745642+repeat).shuffle(order)
        for index,name in enumerate(order):
            directory = a.output/"timings"/f"{repeat:02d}-{index:02d}-{name}"
            result = execute(a,paths,name,specs[name],directory)
            print("TIMING",repeat,name,result["ms_per_step"],flush=True)
        summarize(a.output)


if __name__ == "__main__":
    main()
