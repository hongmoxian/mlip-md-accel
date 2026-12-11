"""Collect CUDA allocation and kernel traces separately from throughput tests."""

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
from dataclasses import replace

from ablate_unified import configurations, digest, environment, input_text, verify_log
from mace_md_lab.xl_unified import artifacts


def summarize_trace(database):
    connection = sqlite3.connect(database)
    tables = {row[0] for row in connection.execute("select name from sqlite_master where type='table'")}
    graph_calls = []
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            graph_calls.extend(connection.execute(f'''select s.value,count(*) from {table} r
                join StringIds s on s.id=r.nameId where s.value like '%GraphLaunch%' group by s.value''').fetchall())
    result = dict(graph_launch_calls=graph_calls)
    if "CUDA_GPU_MEMORY_USAGE_EVENTS" in tables:
        operations = {label:identifier for identifier,label in connection.execute("select id,label from ENUM_CUDA_DEV_MEM_EVENT_OPER")}
        kinds = {identifier:label for identifier,label in connection.execute("select id,label from ENUM_CUDA_MEM_KIND")}
        live, peak = {},{}
        for pid,device,kind,operation,size in connection.execute('''select globalPid,deviceId,memKind,memoryOperationType,bytes
                from CUDA_GPU_MEMORY_USAGE_EVENTS order by start,rowid'''):
            if kinds[kind] not in ("Device","Array","Device Static"):
                continue
            key = (pid,device)
            delta = size if operation == operations["Allocation"] else -size
            live[key] = live.get(key,0)+delta
            if live[key] < 0:
                raise ValueError("Allocation trace starts after a live allocation")
            peak[key] = max(peak.get(key,0),live[key])
        result["cuda_device_peak_MiB"] = max(peak.values())/2**20
        result["memory_metric"] = "Peak live CUDA device/array/static allocations; excludes driver/context overhead and host/managed storage"
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        result["message_kernels"] = [dict(name=name,calls=count,mean_ms=mean_ns/1.e6)
            for name,count,mean_ns in connection.execute('''select s.value,count(*),avg(k.end-k.start)
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
            where s.value like '%symmetrix_r0_%' or s.value like '%symmetrix_factorized_%'
            group by s.value order by s.value''')]
    connection.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmp","model","modules","data","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--symbols",required=True)
    parser.add_argument("--configuration",choices=configurations(),default="candidate")
    parser.add_argument("--graph",action="store_true")
    a = parser.parse_args()
    for name in ("lmp","model","modules","data","output"):
        setattr(a,name,getattr(a,name).resolve())
    a.output.mkdir(parents=True,exist_ok=False)
    metadata,paths = artifacts(a.modules,a.model)
    native = json.loads((a.lmp.parent/"build.json").read_text())
    if native["executable_sha256"] != digest(a.lmp) or (a.graph and not native.get("graph_replay")):
        raise ValueError("A matching executable with the requested Graph capability is required")
    a.precision,a.skin,a.warmup,a.steps,a.windows_per_process = metadata["dtype"],.5,20,20,1
    config = configurations()[a.configuration]
    if a.graph:
        config = replace(config,reuse=1)
    script = a.output/"input"
    script.write_text(input_text(a,paths,config))
    # Nsight records process metadata. Supply only the execution environment it
    # needs, rather than inheriting unrelated login/application credentials.
    keep = {"PATH","LD_LIBRARY_PATH","HOME","USER","LOGNAME","SHELL","TMPDIR",
            "CUDA_VISIBLE_DEVICES","CUDA_CACHE_PATH","NVIDIA_TF32_OVERRIDE",
            "OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
            "SYMMETRIX_JIT_CACHE","SYMMETRIX_JIT_POLICY",
            "MLIP_XL_SPLINE_ROWS","MLIP_REUSE_EV","MLIP_CACHE_DEVICE_PROPERTIES",
            "MLIP_PARALLEL_GUARD","MLIP_LMP_FLAT_EDGE_REFRESH","MLIP_DEVICE_GRAPH"}
    env = {k:v for k,v in environment(config).items() if k in keep}
    env["MLIP_GRAPH_REPLAY"] = "1" if a.graph else "0"
    env["MLIP_GRAPH_AUDIT"] = "0"
    trace = a.output/"trace"
    command = ["nsys","profile","--trace=cuda","--cuda-memory-usage=true",
               "--sample=none","--cpuctxsw=none","--force-overwrite=true","-o",str(trace),
               str(a.lmp),"-k","on","g","1","-sf","kk","-pk","kokkos","neigh","half",
               "newton","on","-in",str(script),"-log","none"]
    with (a.output/"output.log").open("w") as stream:
        subprocess.run(command,cwd=a.output,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    flags = verify_log((a.output/"output.log").read_text(),config,paths)
    database = trace.with_suffix(".sqlite")
    subprocess.run(["nsys","export","--type=sqlite","--force-overwrite=true","--output",str(database),
                    str(trace.with_suffix(".nsys-rep"))],env=env,check=True,stdout=subprocess.DEVNULL)
    summary = summarize_trace(database)
    record = dict(schema=1,profiled=True,configuration=a.configuration,graph_replay=a.graph,command=command,
                  executable_sha256=digest(a.lmp),model_sha256=digest(a.model),
                  execution=flags,**summary,
                  profiler_version=subprocess.check_output(["nsys","--version"],env=env,text=True).strip())
    (a.output/"profile.json").write_text(json.dumps(record,indent=2)+"\n")
    if bool(summary["graph_launch_calls"]) != a.graph:
        raise ValueError("CUDA Graph API activity does not match the requested setting")


if __name__ == "__main__":
    main()
