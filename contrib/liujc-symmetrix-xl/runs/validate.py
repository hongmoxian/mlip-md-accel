"""Independently re-read the archived logs and common-coordinate dumps."""
import csv
import hashlib
import json
import math
import re
import statistics as stats
import sys
from pathlib import Path

root=Path(sys.argv[1])
ref=json.loads((root/"windows.json").read_text())
windows=[]
for r in ref:
    d=root/r["trial"]
    log=(d/"log.lammps").read_bytes()
    assert hashlib.sha256(log).hexdigest()==r["log_sha256"]
    assert "2 completed" in (d/"parser.txt").read_text()
    match=re.findall(r"Loop time of ([\d.eE+-]+) on 1 procs for 300 steps with 5000 atoms",log.decode())
    assert len(match)==1
    ms=float(match[0])*1000/300
    assert abs(ms-r["ms"])<1e-9 and r["builds"]==8
    windows.append(dict(trial=r["trial"],route=r["route"],ms=ms,pair_ms=r["pair_ms"],builds=r["builds"]))
with (root/"windows.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(windows[0]))
    writer.writeheader()
    writer.writerows(windows)
assert len(windows)==9 and len({r["trial"] for r in windows})==9
def read(d):
    text=(d/"final.dump").read_text().splitlines()
    assert len(text)==5009 and text[3]=="5000"
    rows=[list(map(float,line.split())) for line in text[9:]]
    step=int(text[1])
    thermo=re.findall(rf"^\s*{step}\s+5000\s+([^\n]+)$",(d/"log.lammps").read_text(),re.M)
    assert thermo
    return rows,list(map(float,thermo[-1].split()))
checks={}
for snap in ("initial","moving"):
    location = Path(sys.argv[2]) if snap=="moving" else root
    a,ea=read(location/(snap+"-control"))
    for variant in ("onepass","jet"):
        b,eb=read(location/(snap+"-"+variant))
        assert [x[:5] for x in a]==[x[:5] for x in b]
        max_df=max(abs(x-y) for ra,rb in zip(a,b) for x,y in zip(ra[5:],rb[5:]))
        dE=abs(ea[0]-eb[0])/5000
        max_dp=max(abs(x-y) for x,y in zip(ea[1:],eb[1:]))
        assert dE<1e-4 and max_df<1e-3 and max_dp/1602176.6208<1e-4
        checks[snap+"-"+variant]=dict(dE_eV_atom=dE,max_dF_eV_A=max_df,max_dP_bar=max_dp)
summary={k:{field:stats.median(r[field] for r in windows if r["route"]==k) for field in ["ms","pair_ms"]} for k in ("control","onepass","jet")}
for r in windows: assert math.isfinite(r["ms"])
print(json.dumps(dict(medians=summary,checks=checks),indent=2))
