from pathlib import Path
import sys,re,numpy as np,json
g=Path(__file__).resolve().parent
audit=g/sys.argv[1]
frames=sorted(audit.glob('frame-*'),key=lambda p:int(p.name.split('-')[1]))
assert len(frames)==5
dest=audit/'jet-frames.in'
ref_input=(g.parent/'v10rF-js1/input').read_text()
inp=ref_input[:ref_input.index('run 100 post no')]
records=[]
for frame in frames:
    step=int(frame.name.split('-')[1]);state=np.loadtxt(frame)
    if len(sys.argv)==2:
        dump=audit/('coords-'+str(step))
        with dump.open('w') as out:
            out.write(f'ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n5000\nITEM: BOX BOUNDS pp pp pp\n0 39.05\n0 39.05\n0 39.05\nITEM: ATOMS id x y z\n')
            np.savetxt(out,state[:,[0,2,3,4]],fmt=['%d','%.17g','%.17g','%.17g'])
        sampler=next(line for line in ref_input.splitlines() if line.startswith('fix sample '))
        inp+=f'unfix sample\nread_dump "{dump}" {step} x y z box no\n{sampler}\nrun 0 post no\nrun 0 pre yes post no\nwrite_dump all custom forces-{step} id fx fy fz modify sort id format float %.17g\n'
    else:
        folder=g/sys.argv[2]
        row=list(map(float,re.findall(r'^\s*'+str(step)+r'\s+5000\s+([^\n]+)$',(folder/'screen').read_text(),re.M)[-1].split()))
        ev=list(map(float,frame.open().readline()[2:].split()))[2:]
        force=np.loadtxt(folder/f'forces-{step}',skiprows=9)
        state=state[np.argsort(state[:,0])]
        assert np.array_equal(force[:,0],state[:,0])
        err=force[:,1:4]-state[:,5:8]
        records.append(dict(step=step,energy_eV_atom=abs(ev[0]-row[0])/5000,
                            force_max_eV_A=float(abs(err).max()),force_rms_eV_A=float(np.sqrt(np.mean(err**2))),
                            pressure_bar=[abs(a-b) for a,b in zip(ev[1:],row[1:])]))
if len(sys.argv)==2: dest.write_text(inp+'clear\n')
else:
    (folder/'validation.json').write_text(json.dumps(records,indent=2))
    print(records)
