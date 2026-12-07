"""Link the ASE 5+4 pair into a native LAMMPS command-line executable."""
import argparse
import shlex
import subprocess
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent

def compile_flags(build, target):
    lines = (build / f'CMakeFiles/{target}.dir/flags.make').read_text().splitlines()
    return [
        opt for key in ('CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS')
        for opt in shlex.split(next(line.split(' = ', 1)[1] for line in lines if line.startswith(key + ' = ')))
    ]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True, help='Existing CUDA-capable static LAMMPS CMake/Make build')
    parser.add_argument('--src', type=Path, required=True, help='LAMMPS src directory matching that build')
    parser.add_argument('--out', type=Path, required=True, help='Output directory for lmp-ase54 and build objects')
    parser.add_argument('--coverage', type=Path, default=HERE.parents[2]/'src/mace_md_lab/fixed_mace/coverage.c')
    args = parser.parse_args()
    build, src, out = (p.resolve() for p in (args.build, args.src, args.out))
    out.mkdir(exist_ok=True, parents=True)
    def run(cmd):
        subprocess.run(list(map(str, cmd)), cwd=build, check=True)
    link = [s for s in shlex.split((build/'CMakeFiles/lmp.dir/link.txt').read_text())
            if '--dependency-file' not in s]
    compiler = link[0]
    include = sysconfig.get_path('include')
    py_lib = Path(sysconfig.get_config_var('LIBDIR'))
    python = 'python' + sysconfig.get_config_var('LDVERSION')
    run([compiler, *compile_flags(build, 'lammps'), '-I'+include, '-c', HERE/'pair_ase54.cpp', '-o', out/'pair.o'])
    run(['cc', '-O3', '-fPIC', '-c', args.coverage.resolve(), '-o', out/'coverage.o'])
    source = (src/'main.cpp').read_text()
    entry = 'int main(int argc, char **argv)'
    execute = 'lammps->input->file();'
    if source.count(entry) != 1 or source.count(execute) != 1:
        raise ValueError('The LAMMPS main source does not match the expected entry point')
    source = source.replace(entry, 'void register_ase54();\n' + entry)
    source = source.replace(execute, 'register_ase54();\n      ' + execute)
    (out/'main_registered.cpp').write_text(source)
    run([compiler, *compile_flags(build, 'lmp'), '-c', out/'main_registered.cpp', '-o', out/'main.o'])
    i = next(i for i, x in enumerate(link) if x.endswith('main.cpp.o'))
    link[i:i+1] = [str(out/(name+'.o')) for name in ('main', 'pair', 'coverage')]
    link[link.index('-o')+1] = str(out/'lmp-ase54')
    run(link+['-L'+str(py_lib), '-Wl,-rpath,'+str(py_lib), '-l'+python])

if __name__ == '__main__':
    main()
