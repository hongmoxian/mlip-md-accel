"""Benchmark only the R1 reverse module with the validated first-layer module fixed."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

import variants

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"r0_omat_a100_20261209"
sys.path.insert(0,str(PRIOR))
import measure as prior
from trace_summary import summarize

ROUTES = ("control","warp4","warp-pair","adj-l2","reg")
KERNEL = "symmetrix_factorized_reverse_fused_v2"
job = os.environ["SLURM_JOB_ID"]
out = HERE / ("job-" + job)
r0 = PRIOR/"job-744803/r0-onepass.cubin"
archive = PRIOR/"job-744803/round-1-onepass/in.lammps"
build = json.loads((PRIOR/"reference.json").read_text())["build"]
original = prior.OLD/"build/sm80/fp32/omat0-sto/r1-local-edgewarp8.cubin"
snapshot = PRIOR/"job-744803/round-1-control/final.dump"
gold = archive.read_text()
def dump(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")
def preflight():
    prior.preflight()
    assert prior.sha(original)==build["cubin_sha256"]
    assert prior.sha(original.with_suffix(".cu"))==prior.sha(HERE/"r1-local-edgewarp8.cu")==build["source_sha256"]
    assert prior.sha(r0)==json.loads((PRIOR/"job-744803/build.json").read_text())["candidate_cubin"]
    assert all(v in gold for v in [str(r0),str(original),"neighbor 0.5 bin","run 300 pre no post yes","fix sample all ave/time 1 1 1","Sr Ti O","run 100 post no"])
    assert snapshot.read_text().splitlines()[1]=="400"
def occupancy(cubin, threads):
    drv=ct.CDLL("libcuda.so.1");ctx,mod,func=ct.c_void_p(),ct.c_void_p(),ct.c_void_p()
    dev=ct.c_int(0)
    def call(name,*args):
        rc=getattr(drv,name)(*args)
        if rc: raise RuntimeError(name,rc)
    call("cuInit",0);call("cuDeviceGet",ct.byref(dev),0)
    call("cuDevicePrimaryCtxRetain",ct.byref(ctx),dev);call("cuCtxPushCurrent_v2",ctx)
    try:
        call("cuModuleLoad",ct.byref(mod),os.fsencode(cubin));call("cuModuleGetFunction",ct.byref(func),mod,KERNEL.encode())
        def attr(fn,idx,obj):
            val=ct.c_int();call(fn,ct.byref(val),idx,obj);return val.value
        active=ct.c_int()
        call("cuOccupancyMaxActiveBlocksPerMultiprocessor",ct.byref(active),func,threads,ct.c_size_t(0))
        limit=attr("cuDeviceGetAttribute",39,dev)
        return dict(threads=threads,registers=attr("cuFuncGetAttribute",4,func),shared_bytes=attr("cuFuncGetAttribute",1,func),
                    local_bytes=attr("cuFuncGetAttribute",3,func),max_resident_blocks_per_sm=active.value,
                    max_warps_device_per_sm=limit//32,theoretical_occupancy_pct=100*active.value*threads/limit)
    finally:
        if mod.value: call("cuModuleUnload",mod)
        call("cuCtxPopCurrent_v2",ct.byref(ctx));call("cuDevicePrimaryCtxRelease_v2",dev)
def compile_all():
    models={"control":original}; manifest={}
    source=original.with_suffix(".cu").read_text()
    for route in ROUTES:
        cu=out/(route+".cu"); cubin=cu.with_suffix(".cubin")
        cu.write_text(source if route=="control" else variants.build(source,route))
        cmd=["nvcc","-O3","-std=c++17","-arch=sm_80","-Xptxas=-v","-cubin",str(cu),"-o",str(cubin)]
        with cu.with_suffix(".ptxas").open("w") as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        if route=="control": assert prior.sha(cubin)==prior.sha(original)
        else: models[route]=cubin
        manifest[route]=dict(source_sha256=prior.sha(cu),cubin_sha256=prior.sha(cubin),command=cmd,
                             resource=occupancy(cubin,128 if route=="warp4" else 256))
    dump(out/"build.json",manifest)
    return models
def trial(route,name,mode,modules,frame=None):
    prior.base=gold if route=="jet" else gold.replace(str(original),str(modules[route]))
    result=prior.run(route,name,mode,frame)
    if route!="jet":
        log=(out/name/"stdout.txt").read_text()
        assert "R1="+str(modules[route])+" " in log and "R0="+str(r0)+" " in log
    if mode=="nve":assert result["builds"]==8 and result["ms"]>0
    return result
def main():
    preflight()
    out.mkdir();(out/"cache").mkdir()
    dump(out/"hardware.json",prior.arch.current_gpu())
    modules=compile_all()
    prior.ROOT,prior.out,prior.control=HERE,out,r0
    fidelity={}
    for label,frame in [("initial",None),("moving",snapshot)]:
        ref=trial("control",label+"-control","static",modules,frame)
        for route in list(ROUTES[1:])+["jet"]:
            other=trial(route,label+"-"+route,"static",modules,frame)
            fidelity[label+"-"+route]=prior.parity(ref,other)
            dump(out/"validation.json",fidelity)
    runs=list(ROUTES)+["jet"]; shifted=runs[3:]+runs[:3]
    rows=[]
    for i,order in enumerate([runs,runs[::-1],shifted,shifted[::-1]],1):
        for route in order:
            rows.append(trial(route,f"round-{i}-{route}","nve",modules))
            dump(out/"windows.json",rows)
    dump(out/"medians.json",{r:statistics.median(w["ms"] for w in rows if w["route"]==r) for r in runs})
    for route in ROUTES:
        trial(route,"profile-"+route,"profile",modules)
        directory=out/("profile-"+route)
        report=summarize(directory/"trace.sqlite")
        assert KERNEL in [v["name"] for v in report["top_by_mean_kernel_time"]]
        dump(directory/"timeline.json",report)
if __name__=="__main__":
    if os.getenv("PREFLIGHT")=="1": preflight()
    else: main()
