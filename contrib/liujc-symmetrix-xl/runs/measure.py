"""One-card moving-NVE comparison with unchanged archived binary, weights, and sampling."""
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
OLD = RUNS / "edgewarp_single_20261208"
XL = RUNS / "accel_xl020_20261206"
JET = RUNS / "jet_fp32_fill"
REF = OLD / "results/sm80-744257/omat0-sto-fp32-local-2"
JETREF = JET / "results/sm80-744413/omat0-sto-nve-2"
sys.path.insert(0, str(OLD / "scripts"))
# The archived parser and parity routines are shared with job 744257.
sys.argv[:] = [sys.argv[0], "80"]
os.environ.setdefault("SLURM_JOB_ID", "preflight")
import importlib.util
spec = importlib.util.spec_from_file_location("archived_measure", OLD / "scripts/measure.py")
arch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arch)
sha = arch.sha
job = os.environ["SLURM_JOB_ID"]
out = ROOT / ("job-" + job)
base = REF.joinpath("in.lammps").read_text()
jet_input = JETREF.joinpath("in.lammps").read_text()
src = XL / "modules/sm80/r0-tilegrad-f32.cu"
control = src.with_suffix(".cubin")
candidate = out / "r0-onepass.cubin"

def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")

def tokens(script, key):
    matches = [line for line in script.splitlines() if line.startswith(key + " ")]
    assert len(matches) == 1
    return shlex.split(matches[0])

def preflight():
    reference = json.loads((ROOT / "reference.json").read_text())
    jet_ref = json.loads((ROOT / "jet-reference.json").read_text())
    pair = tokens(base, "pair_style")
    def module(key):
        return Path(pair[pair.index(key) + 1])
    build = reference["build"]
    base_source = json.loads(src.with_suffix(".json").read_text())
    assert sha(src) == base_source["source_sha256"]
    assert sha(control) == base_source["cubin_sha256"] and module("jit_r0_device_artifact") == control
    assert sha(module("jit_device_artifact")) == build["cubin_sha256"]
    assert sha(module("jit_m0_device_artifact")) == build["archived_m0_sha256"]
    assert sha(XL / "overlay-sm80/lmp-accel") == build["binary_sha256"]
    assert sha(Path(tokens(base, "pair_coeff")[3])) == build["compact_sha256"]
    assert sha(Path(tokens(base, "read_data")[1])) == sha(Path(tokens(jet_input, "read_data")[1])) == build["data_sha256"]
    assert sha(REF / "in.lammps") == next(r["input_sha256"] for r in reference["windows"] if r["route"] == "local" and r["launch"] == 2)
    assert sha(JET / "sm80/build/lmp") == jet_ref["binary_sha256"]
    assert sha(Path(tokens(jet_input, "pair_style")[2])) == jet_ref["models"]["omat0-sto"]["deployment_sha256"]
    assert sha(JET / "sm80/tmp/744413/stream-overlay/cuequivariance_ops_torch/uniform_1d.py") == jet_ref["models"]["omat0-sto"]["adapter_sha256"]
    assert tokens(base, "neighbor") == ["neighbor","0.5","bin"] and "fix sample all ave/time 1 1 1" in base
    return base_source

def compile_onepass():
    manifest = preflight()
    source = src.read_text()
    begin = "template<int L, int WARPS>\n__device__ __forceinline__ void receiver_channel_tile"
    end = 'extern "C" __global__ __launch_bounds__(reverse_prepare_threads_per_block)'
    assert source.count(begin) == source.count(end) == 1 and "using Scalar = float;" in source
    prefix, tail = source.split(begin)
    old_forward, suffix = tail.split(end)
    assert "case 3: receiver_channel_tile<3,warps>" in old_forward
    new = out / "r0-onepass.cu"
    new.write_text(prefix + (ROOT / "fused.cuh").read_text() + "\n" + end + suffix)
    for label, code, binary in [("control", src, out/"r0-control-rebuild.cubin"), ("onepass", new, candidate)]:
        command = ["nvcc","-O3","-std=c++17","-arch=sm_80","-Xptxas=-v","-cubin",str(code),"-o",str(binary)]
        with (out / ("ptxas-" + label + ".txt")).open("w") as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    write(out/"build.json", dict(baseline=manifest, candidate_source=sha(new), candidate_cubin=sha(candidate), rebuilt_control=sha(out/"r0-control-rebuild.cubin"), nvcc=subprocess.check_output(["nvcc","--version"],text=True)))

def run(route, name, mode, snapshot=None):
    d = out / name
    d.mkdir()
    script = base
    if route.startswith("jet"):
        for field in ("pair_style","pair_coeff"):
            old = next(s for s in script.splitlines() if s.startswith(field+" "))
            new = next(s for s in jet_input.splitlines() if s.startswith(field+" "))
            script = script.replace(old,new)
    elif route == "onepass":
        assert script.count(str(control)) == 1
        script = script.replace(str(control),str(candidate))
    script = script.replace("# No integration fix: Figure 2b explicitly measures static coordinates.\n","")
    script = script.replace("write_dump all custom final.dump id type x y z fx fy fz modify sort id\n","write_dump all custom final.dump id type x y z fx fy fz modify sort id format float %.17g\n")
    if mode == "static":
        start, tail = script.split("run 100 post no")
        dump = tail[tail.index("write_dump"):].strip()
        if snapshot:
            data_command = next(line for line in start.splitlines() if line.startswith("read_data "))
            start = start.replace(data_command,data_command + f'\nread_dump "{snapshot}" 400 x y z box no replace yes')
        script = start + "run 0\n" + dump + "\n"
    elif mode == "profile":
        script = script.replace("run 100 post no","run 24 post no").replace("run 300 pre no post yes","run 16 pre no post yes")
    (d/"in.lammps").write_text(script)
    cmd = ["bash",str(ROOT/"launch.sh"),route] + (["profile"] if mode=="profile" else [])
    with (d/"stdout.txt").open("w") as f:
        subprocess.run(cmd,cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
    log = (d/"log.lammps").read_text()
    stdout = (d/"stdout.txt").read_text()
    parser = subprocess.run([sys.executable,str(arch.PARSER),str(d/"log.lammps")],capture_output=True,text=True)
    (d/"parser.txt").write_text(parser.stdout+parser.stderr)
    assert parser.returncode==0 and "Total wall time:" in log and not re.search(r"^\s*ERROR|Lost atoms:|\bnan\b",log,re.I|re.M)
    loops = re.findall(r"Loop time of ([\deE.+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms",log)
    steps = {"static":[0], "nve":[100,300], "profile":[24,16]}[mode]
    assert [(int(p), int(n), int(a)) for _,p,n,a in loops] == [(1,n,5000) for n in steps]
    assert re.findall(r"Dangerous builds\s*=\s*(\d+)",log) == ["0"]
    if route.startswith("jet"):
        assert ("capture 1 key" in stdout) == (route == "jet")
    else:
        assert "R0="+str(candidate if route == "onepass" else control)+" " in stdout and re.search(r"R0launch=[1-9]\d* R1r=[1-9]\d* flat=1",stdout)
    if mode == "static":
        arch.read_frame(d,5000)
        return d
    pair = float(re.findall(r"^Pair\s*\|[^|]+\|\s*([\d.eE+-]+)",log,re.M)[-1])
    row = dict(route=route,trial=name,ms=1000*float(loops[-1][0])/steps[-1],pair_ms=1000*pair/steps[-1],
               builds=int(re.findall(r"Neighbor list builds\s*=\s*(\d+)",log)[-1]),log_sha256=sha(d/"log.lammps"))
    print(name, row, flush=True)
    return row

def parity(left,right):
    return arch.checked_parity(left,right,5000,32,False)

def main():
    out.mkdir()
    (out/"cache").mkdir()
    write(out/"hardware.json",arch.current_gpu())
    compile_onepass()
    checks={}
    std = run("control","initial-control","static")
    for r in ("onepass","jet"):
        checks["initial-"+r] = parity(std,run(r,"initial-"+r,"static"))
    write(out/"validation.json",checks)
    rows=[]
    for i,order in enumerate([("control","onepass","jet"),("onepass","jet","control"),("jet","control","onepass")],1):
        for r in order:
            rows.append(run(r,f"round-{i}-{r}","nve"))
            write(out/"windows.json",rows)
    frame=out/"round-1-control/final.dump"
    moved=run("control","moving-control","static",frame)
    for r in ("onepass","jet"):
        checks["moving-"+r]=parity(moved,run(r,"moving-"+r,"static",frame))
    write(out/"validation.json",checks)
    assert len({r["builds"] for r in rows})==1
    write(out/"medians.json",{r:statistics.median(w["ms"] for w in rows if w["route"]==r) for r in ("control","onepass","jet")})
    for r in ("control","onepass","jet"):
        try: run(r,"profile-"+r,"profile")
        except Exception: (out/("profile-"+r+"-error.txt")).write_text(traceback.format_exc())
    print("Completed production and same-coordinate validation",flush=True)
if __name__=="__main__":
    if os.environ.get("R0_PREFLIGHT")=="1": print(preflight())
    else: main()
