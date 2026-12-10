from pathlib import Path
import json,sqlite3
from collections import Counter
g=Path(__file__).resolve().parent
def profile(folder):
    con=sqlite3.connect(str(folder/'trace.sqlite'))
    kernels=list(con.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.start'))
    spans=[(a,b) for a,b,_ in kernels]
    tables={row[0] for row in con.execute("select name from sqlite_master where type='table'")}
    for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
        if table in tables: spans.extend(con.execute('select start,end from '+table))
    ordered=sorted(spans)
    high=ordered[0][0];gap=0
    for a,b in ordered:
        gap+=max(0,a-high);high=max(b,high)
    times=Counter();counts=Counter()
    last=None
    for a,b,s in kernels:
        tag=None
        if 'symmetrix_factorized_forward_v2' in s: tag='fwd'
        elif 'symmetrix_factorized_reverse_fused_v2' in s: tag='rev'
        elif 'jet_mlip::cf::' in s:
            if '::tbwd_vec_kernel' in s:
                if last=='R1':tag='vjp'
                last=None
            elif '::bwd_kernel' in s:
                last='R1' if 'Cfg_b2b421a311' in s else 'R0'
                if last=='R1':tag='rev'
            elif '::fwd_kernel' in s and 'Cfg_b2b421a311' in s:tag='fwd'
        if tag:times[tag]+=(b-a)/16e6;counts[tag]+=1
    assert counts['fwd']==counts['rev']==16,(folder,counts)
    if folder.name=='prof-jet': assert counts['vjp']==16
    graph_launch=con.execute("select count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where lower(s.value) like '%graphlaunch%'").fetchone()[0]
    check=con.execute("select sum(end-start)/16e6 from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on id=demangledName where value like '%ParallelReduce%PairSymmetrixMACEKokkos%compute_no_domain_decomposition%lambda(int, int &) (instance 1)%'").fetchone()[0]
    return dict(topology_check_ms=check,r1_fwd_ms=times['fwd'],r1_bwd_ms=times['rev']+times['vjp'],gap_ms=gap/16e6,device_span_ms=(high-ordered[0][0])/16e6,steps=16,graph_launches=graph_launch,kernels=len(kernels))
result={f.name:profile(f) for f in sorted(g.glob('prof-*')) if (f/'trace.sqlite').exists()}
print(json.dumps(result,indent=2))
(g/'profile-results.json').write_text(json.dumps(result,indent=2))
