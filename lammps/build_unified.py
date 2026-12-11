"""Build the unified Medium runtime from a recorded configured XL build.

Native overrides are rebuilt together and linked ahead of the original static
archives. All source, archive and executable hashes are recorded. Optional
object reuse requires matching provenance from this builder. The supplied base
must be the pinned pre-745642 source, not a Graph-patched build. --graph adds
default-off pair-force replay; --md-graph also adds restricted NVE integration
replay. Run compilation on an allocated compute node.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from build_xl_rows import target_flags


BASE_HASHES = {
    "pair": "f85f28d08f4ff8da6cbe547eb5b1e9e367ba70a75dbeae015f98bc166b50d995",
    "device": "d141209bddfaabb2e2653160f7742b76d5f1df0b516ac780433a8a24a9786672",
    "lifecycle": "f4d0bb4272ca824f37b42c06c253e30b7be9fbe403aba47eff5fd95121885833",
    "audit_reader": "f62ed6acfb8a19408b378bdce519a051dbac194b4a944ef6a616af51453b76d3",
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected native source near {old[:100]!r}")
    return source.replace(old, new)


def pair_source(source):
    source = once(source, 'execution_pair_evaluation_count == 1.0 && !paper_speed_m1.empty()',
                  'execution_pair_evaluation_count == 1.0 && !jit_device_artifact.empty() && !jit_r0_device_artifact.empty()')
    source = once(source, '      paper_speed_m1, jit_m0_device_artifact.empty()',
                  '      paper_speed_m1.empty() ? "(automatic)" : paper_speed_m1, jit_m0_device_artifact.empty()')
    source = once(source,
                  '      mace->generated_m1_module_forward_launch_count && mace->generated_m1_module_reverse_launch_count &&',
                  '      (paper_speed_m1.empty() || (mace->generated_m1_module_forward_launch_count && mace->generated_m1_module_reverse_launch_count)) &&')
    at = source.index("/* ---", source.index("auto &inner_references"))
    source = source[:at] + '''// Read once per process; invalid settings fail before any timed step.
static bool unified_option(const char* name) {
  const char* p=std::getenv(name);
  if (!p || !std::strcmp(p,"0")) return false;
  if (!std::strcmp(p,"1")) return true;
  throw std::invalid_argument(std::string(name)+" must be 0 or 1");
}
template<class D> struct EnergyVirialBuffer {
  Kokkos::View<double*,D> gpu;
  Kokkos::View<double*,Kokkos::HostSpace> host;
};
template<class D> auto& energy_virial_buffers() {
  static std::unordered_map<const void*,EnergyVirialBuffer<D>> buffers;
  return buffers;
}
''' + source[at:]
    source = once(source, "  inner_references<DeviceType>().erase(this);",
                  "  inner_references<DeviceType>().erase(this);\n  energy_virial_buffers<DeviceType>().erase(this);")
    source = once(source, '    Kokkos::View<double*,DeviceType> ev7("native54:energy_virial",7);', '''    static const bool reuse=unified_option("MLIP_REUSE_EV");
    typename DeviceType::execution_space evspace;
    Kokkos::View<double*,DeviceType> ev7;
    if (reuse) {
      auto& buffers=energy_virial_buffers<DeviceType>()[this];
      if (!buffers.gpu.extent(0)) {
        buffers.gpu=Kokkos::View<double*,DeviceType>(Kokkos::view_alloc(Kokkos::WithoutInitializing,"ev7.device"),7);
        buffers.host=Kokkos::View<double*,Kokkos::HostSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing,"ev7.host"),7);
      }
      ev7=buffers.gpu;
      Kokkos::deep_copy(evspace,ev7,0.0);
    } else ev7=Kokkos::View<double*,DeviceType>("native54:energy_virial",7);''')
    source = once(source, '    auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),ev7);', '''    Kokkos::View<double*,Kokkos::HostSpace> host;
    if (reuse) {
      host=energy_virial_buffers<DeviceType>()[this].host;
      Kokkos::deep_copy(evspace,host,ev7);
      evspace.fence("Return current step energy and virial");
    } else host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),ev7);''')
    left = source.index("    int changed_node_types = 0;", source.index("bool rebuild_topology"))
    right = source.index("    rebuild_topology = changed_node_types != 0;", left)
    body = source[left:right]
    body = once(body, "    Kokkos::parallel_reduce", '''    static const bool parallel_guard=unified_option("MLIP_PARALLEL_GUARD");
    const int lanes = use_flat && parallel_guard ? 32 : 1;
    Kokkos::parallel_reduce''')
    body = once(body, "      num_nodes,\n      KOKKOS_LAMBDA (const int ii, int& count) {",
                "      num_nodes*lanes,\n      KOKKOS_LAMBDA (const int item, int& count) {\n"
                "        const int ii=item/lanes, lane=item%lanes;")
    body = once(body, "for (int jj=0; jj<num_nodes; ++jj)", "for (int jj=lane; jj<num_nodes; jj+=lanes)")
    body = once(body, "        if (node_types(ii)", "        if (lane!=0) return;\n        if (node_types(ii)")
    return source[:left] + body + source[right:]


def device_source(source):
    source = '#include <cstdlib>\n#include <cstring>\n' + source
    old = '''    if (cudaGetDevice(&device) != cudaSuccess
        || cudaGetDeviceProperties(&properties, device) != cudaSuccess)
        return result;'''
    new = '''    static const bool cache_properties=[](){
        const char* p=std::getenv("MLIP_CACHE_DEVICE_PROPERTIES");
        if (!p || !std::strcmp(p,"0")) return false;
        if (!std::strcmp(p,"1")) return true;
        throw std::invalid_argument("MLIP_CACHE_DEVICE_PROPERTIES must be 0 or 1");
    }();
    if (cudaGetDevice(&device) != cudaSuccess) return result;
    static thread_local DeviceExecutionEnvironment cached;
    if (cache_properties && cached.available && cached.device_ordinal == device) return cached;
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) return result;'''
    source = once(source, old, new)
    at = source.index("#elif defined(KOKKOS_ENABLE_HIP)", source.index("DeviceExecutionEnvironment execution_device_execution_environment()"))
    return source[:at] + "    if (cache_properties) cached=result;\n" + source[at:]


def audit_reader_source(source):
    source = '#include "atom_kokkos.h"\n#include "atom_masks.h"\n#include <cstdlib>\n#include <cstring>\n' + source
    source = once(source,"void ReadDump::atoms()\n{",'''void ReadDump::atoms()
{
  // Qualification-only path: process_atoms writes host arrays, but Kokkos
  // migration may otherwise restore stale device coordinates over them.
  const char* audit_flag=std::getenv("MLIP_AUDIT_RERUN_SYNC");
  auto* snapshot_atom=(audit_flag && !std::strcmp(audit_flag,"1"))
      ? dynamic_cast<AtomKokkos*>(atom) : nullptr;
  if (snapshot_atom) snapshot_atom->sync(Host,ALL_MASK);''')
    return once(source,"  process_atoms();","  process_atoms();\n  if (snapshot_atom) snapshot_atom->modified(Host,ALL_MASK);")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--xl-source", type=Path, required=True)
    parser.add_argument("--lammps-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--reuse",type=Path,help="reuse this builder's unchanged, checksum-verified objects")
    parser.add_argument("--graph",action="store_true",help="add optional, default-off pair-force CUDA Graph replay")
    parser.add_argument("--md-graph",action="store_true",help="also compile restricted NVE force-clear/integration replay")
    parser.add_argument("--experimental-fixed-grid",action="store_true",help="enable exact radial layouts and restricted reciprocal R1 candidates; does not select a performance preset")
    parser.add_argument("--experimental-off-next",action="store_true",help="add default-off OFF23 half-edge, A1, H2 and readout candidates; requires the fixed-grid build")
    parser.add_argument("--experimental-graph-capacity",action="store_true",help="add default-off fixed-capacity cross-topology Pair Graph; requires --md-graph and --experimental-off-next")
    a = parser.parse_args()
    if a.experimental_off_next and not a.experimental_fixed_grid:
        parser.error("--experimental-off-next requires --experimental-fixed-grid")
    if a.experimental_graph_capacity and not (a.md_graph and a.experimental_off_next):
        parser.error("--experimental-graph-capacity requires --md-graph and --experimental-off-next")
    a.graph = a.graph or a.md_graph
    build, xl, lammps, output = map(Path.resolve, (a.build,a.xl_source,a.lammps_source,a.output))
    output.mkdir(exist_ok=False, parents=True)
    bases = {"pair": lammps/"src/KOKKOS/pair_symmetrix_mace_kokkos.cpp",
             "device": xl/"libsymmetrix/source/device_backend.cpp",
             "lifecycle": xl/"libsymmetrix/source/mace_kokkos_factorized_lifecycle.cpp",
             "audit_reader": lammps/"src/read_dump.cpp"}
    hashes = dict(BASE_HASHES)
    if a.graph:
        from unified_graph import pair_graph_source, evaluate_graph_source, m1_graph_source
        bases.update(evaluate=xl/"libsymmetrix/source/mace_kokkos_evaluate.cpp",
                     m1=xl/"libsymmetrix/source/mace_kokkos_second_interaction.cpp")
        hashes.update(evaluate="ff8dc08144f2bd53cab4e740d46ae2247f945410cedbab70ebdb09555c60d0e1",
                      m1="166bdbeb2857a4f133b639d758250b162f2ebf0a3e5e7f1ed4c5bed994d17642")
    if a.md_graph:
        bases["verlet"] = lammps/"src/KOKKOS/verlet_kokkos.cpp"
        hashes["verlet"] = "b8a7b116dcad5407ddb3393ae94ca2d96d707ecc6632959072cc996e88abf6ea"
    if a.experimental_fixed_grid:
        bases["jit_cuda"] = xl/"libsymmetrix/source/mace_jit_cuda_plugin.cpp"
        hashes["jit_cuda"] = "3b67e192ef91f0dc9a2b8635c3e9321dab1cb969f354b6a0f329fae3f2ec1bd9"
        bases["h1"] = xl/"libsymmetrix/source/mace_kokkos_h1_phi1.cpp"
        hashes["h1"] = "b93503e09392b9e03f0ec5ca1269d014fca70ae6b9001940c846feaf891e256a"
        bases["runtime"] = xl/"libsymmetrix/source/mace_kokkos_runtime.cpp"
        hashes["runtime"] = "4b0082cecd04b81dad559cc50ca1ccbdff75fddb256111b75f22b80c60729a56"
    if a.experimental_graph_capacity:
        bases["first"] = xl/"libsymmetrix/source/mace_kokkos_first_interaction.cpp"
        hashes["first"] = "41dad413759e8976c967a734150b70593f3c61aa091cd53b7e8fa93260542855"
    for key, path in bases.items():
        if digest(path) != hashes[key]:
            raise ValueError(f"Unqualified base source: {path}")
    units = {key:output/path.name for key,path in bases.items()}
    units["pair"].write_text(pair_source(bases["pair"].read_text()))
    units["device"].write_text(device_source(bases["device"].read_text()))
    units["lifecycle"].write_bytes(bases["lifecycle"].read_bytes())
    patch = Path(__file__).with_name("patches")/"xl-device-neighbors.patch"
    subprocess.run(["patch", "--batch", "--fuzz=0", units["lifecycle"], patch], check=True)
    units["sampler"] = Path(__file__).with_name("fix_xl_pair_observables.cpp").resolve()
    units["audit_reader"] = output/"read_dump.cpp"
    units["audit_reader"].write_text(audit_reader_source((lammps/"src/read_dump.cpp").read_text()))
    if a.graph:
        units["pair"].write_text(pair_graph_source(units["pair"].read_text()))
        units["evaluate"].write_text(evaluate_graph_source(bases["evaluate"].read_text()))
        units["m1"].write_text(m1_graph_source(bases["m1"].read_text()))
    if a.md_graph:
        from unified_md_graph import INTERFACE, pair_source as md_pair_source, verlet_source
        interface = output/"unified_md_step.h"
        interface.write_text(INTERFACE)
        header_stamp = "// MD interface SHA256: "+digest(interface)+"\n"
        units["pair"].write_text(header_stamp+md_pair_source(units["pair"].read_text()))
        units["verlet"].write_text(header_stamp+verlet_source(bases["verlet"].read_text()))
    if a.experimental_fixed_grid:
        from unified_gradient_cache import pair_source as gradient_pair_source
        from unified_fixed_grid import pair_scope_source, r0_runtime_source
        from unified_edge_order import pair_source as edge_order_source
        from unified_node_order import pair_source as node_order_source
        from unified_h1_gemm import source as h1_source
        from unified_radial_layout import lifecycle_source, r0_lifecycle_source
        units["pair"].write_text(node_order_source(edge_order_source(pair_scope_source(gradient_pair_source(units["pair"].read_text(),max_blocks=64)))))
        units["lifecycle"].write_text(r0_lifecycle_source(lifecycle_source(units["lifecycle"].read_text())))
        units["jit_cuda"].write_text(once(bases["jit_cuda"].read_text(),
            'expectation.persistent_blocks_per_compute_unit > 32)',
            'expectation.persistent_blocks_per_compute_unit > 64)'))
        units["h1"].write_text(h1_source(bases["h1"].read_text()))
        units["runtime"].write_text(r0_runtime_source(bases["runtime"].read_text()))
    if a.experimental_off_next:
        from unified_half_edges import pair_source as half_pair, lifecycle_source as half_lifecycle
        from unified_a1_direct import source as a1_direct
        from unified_readout import source as cooperative_readout
        from unified_h2_gemm import source as h2_gemm
        units["pair"].write_text(half_pair(units["pair"].read_text()))
        units["lifecycle"].write_text(half_lifecycle(units["lifecycle"].read_text()))
        if "m1" not in units:
            raise ValueError("--experimental-off-next requires --graph or --md-graph")
        units["m1"].write_text(h2_gemm(cooperative_readout(a1_direct(units["m1"].read_text()))))
    if a.experimental_graph_capacity:
        from unified_graph_capacity import pair_source as capacity_pair, lifecycle_source as capacity_lifecycle, first_source as capacity_first
        units["pair"].write_text(capacity_pair(units["pair"].read_text()))
        units["lifecycle"].write_text(capacity_lifecycle(units["lifecycle"].read_text()))
        units["first"].write_text(capacity_first(bases["first"].read_text()))
    compiler = subprocess.check_output(["nvcc","--version"],text=True)
    previous = json.loads((a.reuse/"build.json").read_text()) if a.reuse else {}
    if previous and (previous["compiler"] != compiler or any(digest(p) != h for p,h in previous["base_archives"].items())):
        raise ValueError("Reused objects have a different compiler or base archive")
    link = shlex.split((build/"CMakeFiles/lmp.dir/link.txt").read_text())
    cc = str(lammps/"lib/kokkos/bin/nvcc_wrapper")
    def compile_one(item):
        key,unit = item
        native = key in ("device", "lifecycle", "evaluate", "m1", "jit_cuda", "h1", "runtime", "first")
        flags = target_flags(build/("libsymmetrix/CMakeFiles/symmetrix.dir" if native else "CMakeFiles/lammps.dir"))
        flags += ["-I"+str(bases["pair"].parent), "-I"+str(bases["lifecycle"].parent)]
        obj = output/(key+".o")
        command = [cc,*flags,"-c",str(unit),"-o",str(obj)]
        old = previous.get("objects",{}).get(key,{})
        provenance = {}
        if (old.get("source_sha256") == digest(unit) and old["command"][:-4] == command[:-4]
                and digest(a.reuse/(key+".o")) == old["object_sha256"]):
            shutil.copyfile(a.reuse/(key+".o"),obj)
            provenance = dict(reused_from=str(a.reuse.resolve()/(key+".o")),
                              parent_manifest_sha256=digest(a.reuse/"build.json"),
                              requested_command=command)
            command = old["command"]
        else:
            subprocess.run(command, cwd=build/("libsymmetrix" if native else ""), check=True)
        return key, dict(command=command, source_sha256=digest(unit), object_sha256=digest(obj),**provenance)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        objects = dict(pool.map(compile_one, units.items()))
    executable = output/"lmp-unified"
    link[link.index("-o")+1] = str(executable)
    at = link.index("liblammps.a")
    link[at:at] = [str(output/(key+".o")) for key in units]
    subprocess.run(link,cwd=build,check=True)
    archives = {str(build/name):digest(build/name) for name in link if name.endswith(".a") and (build/name).is_file()}
    record = dict(schema=1, graph_replay=a.graph, md_graph=a.md_graph, base_sources=hashes, objects=objects,
                  base_archives=archives, link=link, executable_sha256=digest(executable),
                  compiler=compiler, builder_sha256=digest(__file__))
    if a.experimental_fixed_grid:
        record["experimental_fixed_grid"] = True
        record["configurable_inner_skin"] = True
        record["h1_gemm_option"] = True
        record["r0_block_tuning"] = True
        record["fixed_grid_generators"] = {name:digest(Path(__file__).with_name(name)) for name in
            ("unified_gradient_cache.py","unified_fixed_grid.py","unified_radial_layout.py","unified_edge_order.py","unified_node_order.py","unified_h1_gemm.py")}
    if a.graph:
        record["graph_generator_sha256"] = digest(Path(__file__).with_name("unified_graph.py"))
    if a.experimental_off_next:
        record["experimental_off_next"] = True
        record["half_edge_generator_sha256"] = digest(Path(__file__).with_name("unified_half_edges.py"))
        record["a1_direct_generator_sha256"] = digest(Path(__file__).with_name("unified_a1_direct.py"))
        record["readout_generator_sha256"] = digest(Path(__file__).with_name("unified_readout.py"))
        record["h2_generator_sha256"] = digest(Path(__file__).with_name("unified_h2_gemm.py"))
    if a.experimental_graph_capacity:
        record["experimental_graph_capacity"] = True
        record["capacity_generator_sha256"] = digest(Path(__file__).with_name("unified_graph_capacity.py"))
    if a.md_graph:
        record["md_graph_generator_sha256"] = digest(Path(__file__).with_name("unified_md_graph.py"))
        record["md_interface_sha256"] = digest(interface)
    (output/"build.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    main()
