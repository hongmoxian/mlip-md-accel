from pathlib import Path
import sys, re, subprocess, json
try:
    import numpy as np
except ModuleNotFoundError:
    import os
    py='/opt/gengzi/pub/softwares/venvs/mace-0.3.14-sm80/bin/python'
    os.execv(py,[py,*sys.argv])
g=Path(__file__).resolve().parent
f=g.parent
audit=g/sys.argv[1]
source=(f/'v10rF-s320/input').read_text()
data=Path(re.search(r'read_data "([^"]+)"',source)[1]).read_text()
frames=sorted(audit.glob('frame-*'), key=lambda p:int(p.name.split('-')[1]))
assert len(frames)==5,frames
summary=[]
for frame in frames:
    state=np.loadtxt(frame)
    state=state[np.argsort(state[:,0])]
    assert np.array_equal(state[:,0],np.arange(1,5001))
    build,integrated,*ev=map(float,frame.open().readline()[2:].split())
    assert integrated==1
    folder=audit/('ref-'+frame.name)
    folder.mkdir(exist_ok=True)
    lines=data.splitlines()
    start=lines.index('Atoms # atomic')+2
    for i,row in enumerate(state):
        lines[start+i]='%d %d %.17g %.17g %.17g'%tuple(row[:5])
    inp=source[:source.index('run 100 post no')]+('run 0\nwrite_dump all custom forces id fx fy fz modify sort id format float %.17g\nclear\n')
    inputs=folder/'state.data'
    inputs.write_text('\n'.join(lines)+'\n')
    inp=re.sub(r'read_data "[^"]+"',f'read_data "{inputs}"',inp)
    (folder/'reference.in').write_text(inp)
    label=audit.name+'/'+folder.name+'-run'
    subprocess.run(['bash','-l',str(g/'test.sh'),'base',label,str(folder/'reference.in')],check=True)
    out=g/label
    ref=np.loadtxt(out/'forces',skiprows=9)
    assert np.array_equal(ref[:,0],state[:,0])
    evref=list(map(float,re.findall(r'^\s*0\s+5000\s+([^\n]+)$',(out/'screen').read_text(),re.M)[-1].split()))
    force_error=state[:,5:8]-ref[:,1:4]
    masses=np.array([0.,87.62,47.867,15.999])
    # LAMMPS units metal, dt in ps and mass in g/mol.
    dt=0.0005
    dtfm=0.5*dt*(1.0/1.0364269e-4)/masses[state[:,1].astype(int),None]
    vexpected=state[:,8:11]+2*dtfm*state[:,5:8]
    xexpected=state[:,2:5]+dt*state[:,11:14]
    record=dict(step=int(frame.name.split('-')[1]),topology_generation=int(build),
                energy_eV_atom=abs(ev[0]-evref[0])/5000,
                force_max_eV_A=float(abs(force_error).max()),
                force_rms_eV_A=float(np.sqrt(np.mean(force_error**2))),
                pressure_bar=[float(abs(a-b)) for a,b in zip(ev[1:],evref[1:])],
                velocity_error_A_ps=float(abs(vexpected-state[:,11:14]).max()),
                position_error_A=float(abs(xexpected-state[:,14:17]).max()))
    summary.append(record)
    print(record,flush=True)
(audit/'validation.json').write_text(json.dumps(summary,indent=2))
