from pathlib import Path
from statistics import median
import hashlib,zipfile,json,re,subprocess
g=Path(__file__).resolve().parent
uuid=(g/'base-first/gpu').read_text().splitlines()[1].split(', ')[1]
files=set()
def add(*paths):
    for path in paths:
        p=g/path
        if not p.is_file(): raise FileNotFoundError(p)
        files.add(p)
def timing(labels):
    t=[]
    for name in labels:
        folder=g/name
        screen=(folder/'screen').read_text()
        add(name+'/input',name+'/screen',name+'/gpu')
        assert (folder/'gpu').read_text().splitlines()[1].split(', ')[1]==uuid
        times=re.findall(r'Loop time of ([\d.eE+-]+) on 1 procs for 300 steps with 5000 atoms',screen)
        assert len(times)==1 and 'Dangerous builds = 0' in screen and 'Total wall time' in screen
        t.append(float(times[0])*1000/300)
    return dict(labels=labels,ms=t,median_ms=median(t))
rounds=range(1,4)
def series(prefix,infix):
    return {key:timing([pattern.format(i) for i in rounds]) for key,pattern in zip(prefix,infix)}
baseline=series(['off','graph','jet'],['off-r{}','graph-r{}','jet-r{}'])
final=series(['off','parallel_check','parallel_check_graph','jet'],
             ['reference-off-{}','guard-off-{}','guard-graph-{}','guard-jet-{}'])
for batch,name in [(baseline,'graph'),(final,'parallel_check_graph')]:
    batch['jet_over_graph']=[a/b for a,b in zip(batch['jet']['ms'],batch[name]['ms'])]
    batch['median_jet_over_median_graph']=batch['jet']['median_ms']/batch[name]['median_ms']
    batch['target_ms']=batch['jet']['median_ms']/1.2
add('audit-1/validation.json','audit-guard/validation.json','jet-check-fixed/validation.json','jet-check-fixed/screen',
    'profile-results.json','allocation-745642.log','base-first/screen','jet-first/screen','graph-smoke/screen')
for d in ['audit-1','audit-guard']:
    add(d+'/screen',d+'/input')
    for p in (g/d).glob('frame-*'):
        add(str(p.relative_to(g)),d+'/ref-'+p.name+'-run/screen',d+'/ref-'+p.name+'-run/forces')
for p in (g/'jet-check-fixed').glob('forces-*'):add(str(p.relative_to(g)))
for f in g.glob('prof-*'):
    if f.is_dir():add(f.name+'/trace.sqlite',f.name+'/screen',f.name+'/gpu',f.name+'/input')
add('pair.cpp','guard.cpp','evaluate.cpp','m1.cpp','verlet.cpp','step_graph.h',
    'build-m1.py','build-guard.py','build.py','test.sh','test-guard.sh','validate.py',
    'jet-frames.py','profile.sh','profile-guard.sh','summarize-profiles.py','rounds.sh','guard-rounds.sh','bundle.py','rebuild.sh','REPRODUCE.txt','verify-cases.py')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as r:
        for chunk in iter(lambda:r.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
f=g.parent; w=f.parent
paths=[f/'order.cubin',f/'r0recv.cube.cubin',w/'xlmods-om/m1-upstream.cubin',w/'xlmods-om/m0-upstream.cubin',
       f/'omat-320.json',w/'models/om-jet.pt',f/'lmp-sample',g/'lmp-graph',g/'lmp-guard',f/'lmp-jet-sample',
       Path(re.search(r'read_data "([^"]+)"',(g/'guard-graph-1/input').read_text())[1])]
result=dict(job_id=745642,physical_gpu=uuid,cluster_directory=str(g),timing_original_check=baseline,timing_parallel_check=final,
            same_coordinates={d:json.loads((g/d/'validation.json').read_text()) for d in ['audit-1','audit-guard','jet-check-fixed']},
            profile=json.loads((g/'profile-results.json').read_text()),sha256={str(p):digest(p) for p in paths})
(g/'results.json').write_text(json.dumps(result,indent=2))
add('results.json')
with zipfile.ZipFile(g/'sto5000-graph-745642.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):z.write(p,p.relative_to(g))
print(json.dumps([baseline,final]))
print('zip', (g/'sto5000-graph-745642.zip').stat().st_size)
