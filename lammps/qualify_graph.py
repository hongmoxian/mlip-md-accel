"""Qualify actual pair Graph replays, then alternate serial whole-step timings."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from ablate_unified import Configuration, audit_error, digest, execute, summarize
from mace_md_lab.xl_unified import artifacts
from run import CASES


def replay_frames(directory, output, count=6):
    """Select frames proven to have used replay, spanning topology generations."""
    log = (directory/"output.log").read_text()
    steps = [(int(s),int(g)) for s,g in re.findall(r"MLIP_GRAPH_REPLAY step=(\d+) generation=(\d+)",log)]
    if len(steps) < count or len({g for _,g in steps}) < 3:
        raise ValueError("Insufficient replay/topology-generation coverage")
    chosen = [steps[round(i*(len(steps)-1)/(count-1))] for i in range(count)]
    selected = {s for s,_ in chosen}
    output.mkdir(parents=True,exist_ok=False)
    pieces = (directory/"frames.dump").read_text().split("ITEM: TIMESTEP\n")[1:]
    frames = [piece for piece in pieces if int(piece.splitlines()[0]) in selected]
    if len(frames) != count:
        raise ValueError("Replay force frames were not saved")
    (output/"frames.dump").write_text("".join("ITEM: TIMESTEP\n"+piece for piece in frames))
    shutil.copyfile(directory/"output.log",output/"output.log")
    (output/"selection.json").write_text(json.dumps(chosen,indent=2)+"\n")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmp","reference-lmp","model","modules","preset","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--case",choices=CASES,required=True)
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--warmup",type=int,default=100)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--audit-only",action="store_true")
    a = parser.parse_args()
    for name in ("lmp","reference_lmp","model","modules","preset","output"):
        setattr(a,name,getattr(a,name).resolve())
    a.output.mkdir(parents=True,exist_ok=False)
    if min(a.rounds,a.warmup,a.steps) < 1:
        raise ValueError("Positive round and step counts required")
    for executable,feature in ((a.lmp,True),(a.reference_lmp,False)):
        native = json.loads((executable.parent/"build.json").read_text())
        if native["graph_replay"] != feature or native["executable_sha256"] != digest(executable):
            raise ValueError("Native provenance mismatch")
    metadata,paths = artifacts(a.modules,a.model)
    preset = json.loads(a.preset.read_text())
    model = preset["models"][digest(a.model)]
    a.data,a.symbols,a.atoms,_,_ = CASES[a.case]
    if (a.case not in model["cases"] or digest(a.data) != model["data_sha256"][a.case]
            or metadata["arch"] != preset["arch"] or metadata["dtype"] != preset["precision"]):
        raise ValueError("Preset qualification scope mismatch")
    selected = Configuration(**model["configuration"])
    buffered = replace(selected,reuse=1)
    a.precision,a.skin,a.windows_per_process = metadata["dtype"],model["skin"],1
    a.audit_every = 1
    experiment = dict(schema=1,phase="pair-Graph",case=a.case,atoms=a.atoms,precision=a.precision,
        spline_points=json.loads(a.model.read_text())["compact_radial"]["num_spline_points"],
        model_sha256=digest(a.model),data_sha256=digest(a.data),executable_sha256=digest(a.lmp),
        reference_executable_sha256=digest(a.reference_lmp),preset_sha256=digest(a.preset),
        module_manifest_sha256=digest(a.modules/"unified.json"),driver_sha256=digest(__file__),
        warmup=a.warmup,steps=a.steps,rounds=a.rounds,windows_per_process=1,
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv"],text=True))
    (a.output/"experiment.json").write_text(json.dumps(experiment,indent=2)+"\n")
    a.graph_replay = True
    execute(a,paths,"graph",buffered,a.output/"audit/trajectory",audit=True)
    chosen = replay_frames(a.output/"audit/trajectory",a.output/"audit/replayed")
    audits = {}
    a.graph_replay = False
    graph_executable = a.lmp
    for name,config,executable in (("graph_off",buffered,a.lmp),("original_control",Configuration(),a.reference_lmp)):
        a.lmp = executable
        folder = a.output/"audit"/name
        execute(a,paths,name,config,folder,audit=True,reference=a.output/"audit/replayed/frames.dump")
        audits[name] = audit_error(a.output/"audit/replayed",folder,a.atoms)
        if not audits[name]["passed"]:
            (a.output/"audit.json").write_text(json.dumps(audits,indent=2)+"\n")
            raise ValueError(f"Graph replay failed same-coordinate audit: {name}")
    a.lmp = graph_executable
    audits["replayed_frames"] = chosen
    (a.output/"audit.json").write_text(json.dumps(audits,indent=2)+"\n")
    print("AUDIT",json.dumps(audits),flush=True)
    if a.audit_only:
        return
    specs = [("control",Configuration(),False),("selected",selected,False),
             ("selected_buffers",buffered,False),("graph",buffered,True)]
    for repeat in range(a.rounds):
        order = specs[repeat%4:]+specs[:repeat%4]
        if repeat%2:
            order = order[::-1]
        for index,(name,config,graph) in enumerate(order):
            a.graph_replay = graph
            result = execute(a,paths,name,config,a.output/"timings"/f"{repeat:02d}-{index:02d}-{name}")
            print("TIMING",repeat,name,result["ms_per_step"],flush=True)
        summarize(a.output)


if __name__ == "__main__":
    main()
