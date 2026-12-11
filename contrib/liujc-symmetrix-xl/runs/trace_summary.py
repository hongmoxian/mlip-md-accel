"""Reduce Nsight GPU activity between consecutive NVE integration kernels, in ms per step."""
import argparse
import collections
import json
import sqlite3
import statistics
from pathlib import Path

def union(intervals):
    end=-1
    duration=0
    for a,b in sorted(intervals):
        if b>end:
            duration += b-max(a,end)
            end=b
    return duration

def summarize(path):
    db=sqlite3.connect("file:"+str(path)+"?mode=ro",uri=True)
    names=dict(db.execute("select id,value from StringIds"))
    tables={x for x, in db.execute("select name from sqlite_master where type='table'")}
    kt="CUPTI_ACTIVITY_KIND_KERNEL"
    ks=[(a,b,names[n]) for a,b,n in db.execute(f"select start,end,demangledName from {kt} order by start")]
    intervals=[(a,b) for a,b,_ in ks]
    for tab in ("CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET","CUPTI_ACTIVITY_KIND_MEMCPY2"):
        if tab in tables:
            intervals.extend(db.execute(f"select start,end from {tab}"))
    byname=collections.defaultdict(list)
    for a,b,n in ks: byname[n].append(a)
    reported={n:len(v) for n,v in byname.items() if "nve" in n.lower() and len(v)>10}
    anchors=[n for n in reported if "initial" in n.lower()]
    if len(anchors)!=1:
        anchors=[n for n in reported if "final" in n.lower()]
    if len(anchors)!=1:
        raise RuntimeError("Unable to identify a unique NVE integration kernel: "+str(reported))
    times=sorted(byname[anchors[0]])
    # Profile run has 24 warm-up and 16 measured steps. Take the last 12 complete intervals.
    assert len(times)>=36,(len(times),anchors)
    times=times[-13:]
    steps=[]
    for left,right in zip(times,times[1:]):
        inside=[(a,b,n) for a,b,n in ks if left<=a<right]
        busy=union((max(a,left),min(b,right)) for a,b in intervals if a<right and b>left)
        costs=collections.Counter()
        for a,b,n in inside: costs[n]+=(min(b,right)-a)/1e6
        steps.append(dict(step_ms=(right-left)/1e6,device_active_ms=busy/1e6,no_recorded_device_activity_ms=(right-left-busy)/1e6,
                          kernel_count=len(inside),r0_forward_ms=costs["symmetrix_r0_forward_v1"],kernel_cost=costs))
    allnames={n for row in steps for n in row["kernel_cost"]}
    top=sorted(((sum(r["kernel_cost"][n] for r in steps)/len(steps),n) for n in allnames),reverse=True)[:15]
    return dict(anchor=anchors[0],observed_anchor_count=len(byname[anchors[0]]),intervals=len(steps),median={k:statistics.median(r[k] for r in steps) for k in steps[0] if k!="kernel_cost"},top_by_mean_kernel_time=[{"ms":v,"name":n} for v,n in top],windows=[{k:v for k,v in r.items() if k!="kernel_cost"} for r in steps])
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("sqlite",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    a.output.write_text(json.dumps(summarize(a.sqlite),indent=2)+"\n")
