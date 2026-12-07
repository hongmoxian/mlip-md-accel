"""Link the row-aware XL core for LAMMPS and ASE from a configured CUDA LAMMPS build."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess
import sysconfig


def target_flags(directory):
    options = dict(line.split(" = ", 1) for line in (directory / "flags.make").read_text().splitlines()
                   if " = " in line)
    return [flag for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS")
            for flag in shlex.split(options[key])]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--xl-source", type=Path, required=True)
    p.add_argument("--patched", type=Path, required=True)
    p.add_argument("--pair-object", type=Path, help="project pair object, if outside liblammps.a")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bindings-only", action="store_true", help="reuse native objects from this build")
    a = p.parse_args()
    build, root, patched, output = [x.resolve() for x in
        (a.build, a.xl_source, a.patched, a.output)]
    output.mkdir(parents=True, exist_ok=True)
    flags = target_flags(build/"libsymmetrix/CMakeFiles/symmetrix.dir")
    link = [v for v in shlex.split((build/"CMakeFiles/lmp.dir/link.txt").read_text()) if not v.startswith("-Wl,--dependency-file")]
    cc = link[0]
    def compile_one(unit):
        obj = output/(unit.stem+".o")
        subprocess.run([cc, *flags, "-c", unit, "-o", obj], cwd=build/"libsymmetrix", check=True)
        return str(obj)
    units = [patched/"libsymmetrix/source"/name for name in (
        "mace_kokkos_factorized_lifecycle.cpp", "mace_kokkos_factorized_execution.cpp", "mace_kokkos_h1_phi1.cpp"
    )]
    if a.bindings_only:
        native = [str(output/(unit.stem+".o")) for unit in units]
    else:
        with ThreadPoolExecutor(3) as pool:
            native = list(pool.map(compile_one, units))
    link[link.index("-o")+1] = str(output/"lmp-rows")
    index = link.index("liblammps.a")
    pair_objects = [str(a.pair_object.resolve())] if a.pair_object else []
    link[index:index] = [*pair_objects, *native]
    if not a.bindings_only:
        sampler = Path(__file__).with_name("fix_xl_pair_observables.cpp")
        sampler_object = output / "fix_xl_pair_observables.o"
        subprocess.run([cc, *target_flags(build/"CMakeFiles/lammps.dir"), "-c", sampler,
                        "-o", sampler_object], cwd=build, check=True)
        link.insert(index, str(sampler_object))
        subprocess.run(link, cwd=build, check=True)
    # The private Python extension uses XL's original bindings and the same core objects.
    # Module-local types keep it independent of the stock wheel that supplies the frontend.
    binding = (patched/"symmetrix/source/cpp/mace_kokkos.cpp").read_text()
    binding = binding.replace("(m, class_name)", "(m, class_name, py::module_local())",1)
    binding = binding.replace("py::init(&load_mace_kokkos<Precision>)", "py::init<const std::string&, const std::string&>()")
    binding = binding.replace('    bind_mace_kokkos<float>(m, "MACEKokkosFloat");', '')
    binding += '''
PYBIND11_MODULE(_mlip_xl_rows, m) {
    bind_mace_kokkos(m);
    m.def("initialize", [](){ if (!Kokkos::is_initialized()) _init_kokkos(); });
    m.def("finalize", [](){ if (Kokkos::is_initialized() && !_kokkos_live_object_count()) _finalize_kokkos(); });
}
'''
    unit = output/"rows_python.cpp"
    unit.write_text(binding)
    flags.extend(["-I"+sysconfig.get_paths()["include"], "-I"+str(root/"symmetrix/source/cpp"),
                  "-I"+str(root/"symmetrix/external/pybind11/include"), "-fvisibility=hidden", "-O1"])
    obj = compile_one(unit)
    libs = link[link.index("liblammps.a")+1:]
    name = "_mlip_xl_rows" + sysconfig.get_config_var("EXT_SUFFIX")
    cuda_arch = next(arg for arg in flags if arg.startswith("-arch=sm_"))
    subprocess.run([cc, "-shared", cuda_arch, "-Wl,-Bsymbolic", "-Wl,--exclude-libs,ALL",
                    obj, *native, *libs, "-o", output/name], cwd=build, check=True)


if __name__ == "__main__":
    main()
