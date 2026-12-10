from pathlib import Path
import sys, shlex, subprocess
g=Path(__file__).resolve().parent
f=g.parent
w=f.parent
b=w/'xl-build/32b6d4ece002f393'
k=w/'xl-lammps/src/KOKKOS'
nvcc=str(w/'xl-lammps/lib/kokkos/bin/nvcc_wrapper')
spec={'pair':('CMakeFiles/lammps.dir',k),'verlet':('CMakeFiles/lammps.dir',k),'evaluate':('libsymmetrix/CMakeFiles/symmetrix.dir',w/'xl-src/libsymmetrix/source')}
spec['m1']=spec['evaluate']
spec['guard']=spec['pair']
if sys.argv[1]=='link':
    link=shlex.split((b/'CMakeFiles/lmp.dir/link.txt').read_text())
    link[link.index('-o')+1]=str(g/'lmp-guard')
    j=link.index('liblammps.a')
    link[j:j]=[str(f/'v10sample-xl'/s) for s in ['compute_pressure.o','fix_ave_time.o']]+[str(g/s) for s in ['guard.o','verlet.o']]
    j=link.index('libsymmetrix/libsymmetrix.a')
    link[j:j]=[str(f/'cache-props.o'),str(g/'evaluate.o'),str(g/'m1.o')]
    subprocess.run(link,cwd=b,check=True)
else:
    name=sys.argv[1]
    flagsdir,inc=spec[name]
    args=[]
    for line in (b/flagsdir/'flags.make').read_text().splitlines():
        if line.startswith(('CXX_DEFINES =','CXX_INCLUDES =','CXX_FLAGS =')):
            args+=shlex.split(line.split('=',1)[1])
    subprocess.run([nvcc,*args,'-I'+str(inc),'-c',str(g/(name+'.cpp')),'-o',str(g/(name+'.o'))],cwd=b,check=True)
