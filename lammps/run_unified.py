"""Run a recorded Medium preset, optionally with pair or NVE MD Graph replay."""

import argparse
import json
import math
import os
import re
import subprocess
from dataclasses import replace
from pathlib import Path

from mace_md_lab.unified_runtime import Configuration, digest, execute
from run import CASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmp","model","modules","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--preset",type=Path,
                        default=Path(__file__).with_name("presets")/"unified-medium-a100-fp32.json",
                        help="model/kernel preset (default: selected A100 FP32 Medium configuration)")
    parser.add_argument("--case",choices=CASES,required=True)
    parser.add_argument("--warmup",type=int,default=100)
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--graph-capacity",choices=("off","reserve","dynamic"),default="off",
                        help="experimental edge storage: original extents, reserved storage, or fixed extents with device active counts")
    parser.add_argument("--capacity-margin",type=float,default=1.25,
                        help="edge capacity/active-edge ratio at growth (default: 1.25)")
    parser.add_argument("--topology-replay",action="store_true",
                        help="reuse Pair Graph across compatible topology changes; requires --graph-capacity dynamic --replay pair")
    graph_options = parser.add_mutually_exclusive_group()
    graph_options.add_argument("--replay",choices=("off","pair","md"),
                               help="Graph scope: disabled, pair force, or pair force plus NVE integration (default: off)")
    graph_options.add_argument("--graph",dest="graph_replay",action="store_true",help=argparse.SUPPRESS)
    graph_options.add_argument("--md-graph",action="store_true",help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.replay is not None:
        a.graph_replay, a.md_graph = a.replay != "off", a.replay == "md"
    a.graph_replay = a.graph_replay or a.md_graph
    for name in ("lmp","model","modules","preset","output"):
        setattr(a,name,getattr(a,name).resolve())
    from mace_md_lab.xl_unified import artifacts
    metadata,paths = artifacts(a.modules,a.model)
    preset = json.loads(a.preset.read_text())
    model = preset["models"].get(digest(a.model))
    if not model or a.case not in model["cases"]:
        raise ValueError("This model/case has not been qualified by the selected preset")
    if metadata["arch"] != preset["arch"] or metadata["dtype"] != preset["precision"]:
        raise ValueError("Preset architecture/precision does not match the module bundle")
    native = json.loads((a.lmp.parent/"build.json").read_text())
    if native["executable_sha256"] != digest(a.lmp) or (a.graph_replay and not native.get("graph_replay")):
        raise ValueError("A matching executable with the requested Graph capability is required")
    if a.md_graph and not native.get("md_graph"):
        raise ValueError("This executable does not support MD Graph replay")
    if not math.isfinite(a.capacity_margin) or not 1 <= a.capacity_margin <= 2:
        raise ValueError("Capacity margin must be in [1,2]")
    if a.graph_capacity != "off" and (not native.get("experimental_graph_capacity") or a.md_graph):
        raise ValueError("Capacity mode requires an experimental graph-capacity build and excludes MD Graph")
    if a.topology_replay and (a.graph_capacity != "dynamic" or not a.graph_replay or a.md_graph):
        raise ValueError("Topology replay requires --graph-capacity dynamic --replay pair")
    os.environ.update(MLIP_GRAPH_CAPACITY=str(("off","reserve","dynamic").index(a.graph_capacity)),
                      MLIP_GRAPH_CAPACITY_MARGIN=str(a.capacity_margin),
                      MLIP_GRAPH_TOPOLOGY_REUSE=str(int(a.topology_replay)),
                      MLIP_GRAPH_POISON_TAIL="0")
    a.precision = metadata["dtype"]
    a.data,a.symbols,a.atoms,_,_ = CASES[a.case]
    if digest(a.data) != model["data_sha256"][a.case]:
        raise ValueError("Preset input structure checksum mismatch")
    a.skin = model["skin"]
    a.windows_per_process = 1
    if a.steps < 1 or a.warmup < 1:
        raise ValueError("Warmup and measurement steps must be positive")
    config = Configuration(**model["configuration"])
    original_r0_blocks = 3 if a.precision == "float32" else 4
    if config.r0_blocks not in (0,original_r0_blocks) and not native.get("r0_block_tuning"):
        raise ValueError("This native build does not support experimental R0 block scheduling")
    if preset.get("experimental") and a.precision == "float32":
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    ordering = dict(MLIP_NODE_ORDER="0", MLIP_EDGE_ORDER="0")
    requested = dict(model.get("runtime_environment", {}))
    next_options = {}
    for key in ("MLIP_NEXT_HALF_EDGES", "MLIP_NEXT_A1_GEMM", "MLIP_NEXT_READOUT", "MLIP_NEXT_H2_GEMM"):
        value = str(requested.pop(key, "0"))
        if value not in (("0", "1", "2") if key == "MLIP_NEXT_HALF_EDGES" else ("0", "1")):
            raise ValueError("Invalid OFF23 follow-up option: " + key)
        next_options[key] = value
    if any(v != "0" for v in next_options.values()) and not native.get("experimental_off_next"):
        raise ValueError("OFF23 follow-up options require --experimental-off-next in the native build")
    half_module = b'mlip_xl_r1_half_edges_v1' in paths[config.r1].read_bytes()
    if half_module != (next_options["MLIP_NEXT_HALF_EDGES"] != "0"):
        raise ValueError("Cached half-edge module and runtime option must be selected together")
    if a.graph_capacity != "off" and next_options["MLIP_NEXT_HALF_EDGES"] != "1":
        raise ValueError("Experimental capacity mode requires the qualified cached half-edge recipe")
    for key in list(os.environ):
        if key.startswith("MLIP_NEXT_"):
            os.environ.pop(key)
    os.environ.update(next_options)
    h1_gemm = str(requested.pop("MLIP_H1_GEMM", "0"))
    if h1_gemm not in ("0", "1"):
        raise ValueError("H1 GEMM must be 0 or 1")
    if h1_gemm == "1" and not native.get("h1_gemm_option"):
        raise ValueError("This native build does not support the H1 GEMM option")
    inner_skin = float(requested.pop("MLIP_INNER_SKIN", "0.15"))
    if not math.isfinite(inner_skin) or not 0.01 <= inner_skin <= 1.0:
        raise ValueError("Internal skin must be in [0.01,1.0] Angstrom")
    if inner_skin != 0.15 and not native.get("configurable_inner_skin"):
        raise ValueError("This native build does not support a configurable internal skin")
    if any(key not in ordering or str(value) not in ("0", "1", "2")
           for key,value in requested.items()):
        raise ValueError("Preset runtime_environment only accepts node/edge ordering modes 0,1,2")
    ordering.update({key:str(value) for key,value in requested.items()})
    if any(value != "0" for value in ordering.values()) and not native.get("experimental_fixed_grid"):
        raise ValueError("Internal ordering requires the experimental fixed-grid native build")
    os.environ.update(ordering)
    os.environ["MLIP_INNER_SKIN"] = str(inner_skin)
    os.environ["MLIP_H1_GEMM"] = h1_gemm
    experimental_markers=(b'mlip_xl_r0_aos4_v1',b'mlip_xl_r1_aos4_v1',b'mlip_xl_r1_path4_v1',b'mlip_xl_r1_reciprocal_v1')
    if any(marker in paths[key].read_bytes() for key in (config.r0,config.r1) for marker in experimental_markers):
        if not native.get("experimental_fixed_grid"):
            raise ValueError("These radial-layout/reciprocal modules require a matching experimental fixed-grid native build")
    if a.graph_replay:
        config = replace(config,reuse=1)
    result = execute(a,paths,model["name"],config,a.output)
    log = (a.output/"output.log").read_text()
    for key,marker in (("MLIP_NODE_ORDER","MLIP_NODE_ORDER"),("MLIP_EDGE_ORDER","MLIP_EDGE_ORDER")):
        if ordering[key] != "0" and f"{marker} mode={ordering[key]} " not in log:
            raise ValueError("Requested internal ordering did not activate: "+key)
    if native.get("configurable_inner_skin") and config.flat:
        observed = re.findall(r"NATIVE54_XL inner buffer ([\deE.+-]+) A", log)
        if len(observed) != 1 or float(observed[0]) != inner_skin:
            raise ValueError("Requested internal skin did not activate")
    if h1_gemm == "1" and "MLIP_H1_GEMM enabled precision=FP32-pedantic" not in log:
        raise ValueError("Requested H1 GEMM did not activate")
    for key,marker in (("MLIP_NEXT_HALF_EDGES", "MLIP_HALF_EDGES mode="),
                       ("MLIP_NEXT_A1_GEMM", "MLIP_A1_DIRECT enabled FP32-pedantic"),
                       ("MLIP_NEXT_READOUT", "MLIP_COOPERATIVE_READOUT enabled"),
                       ("MLIP_NEXT_H2_GEMM", "MLIP_H2_GEMM enabled FP32-pedantic")):
        if next_options[key] != "0" and marker not in log:
            raise ValueError("Requested OFF23 follow-up option did not activate: " + key)
    result.update(model_sha256=digest(a.model),data_sha256=digest(a.data),
                  executable_sha256=digest(a.lmp),preset_sha256=digest(a.preset),
                  module_manifest_sha256=digest(a.modules/"unified.json"),graph_replay=a.graph_replay,
                  tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
                  gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv"],text=True))
    capacity = re.findall(r"MLIP_CAPACITY_STATS ([^\n]+)",log)
    if a.graph_capacity != "off":
        if len(capacity) != 1:
            raise ValueError("Requested capacity mode did not produce counters")
        result["capacity_counts"] = {k:int(v) for k,v in (x.split("=") for x in capacity[0].split())}
    result.update(graph_capacity=a.graph_capacity,capacity_margin=a.capacity_margin,
                  topology_replay=a.topology_replay)
    (a.output/"record.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({key:result[key] for key in ("name","ms_per_step","us_per_atom_step","graph_replay","md_graph","graph_capacity","topology_replay")}))


if __name__ == "__main__":
    main()
