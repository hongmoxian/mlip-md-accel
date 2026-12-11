"""Optional pair-force CUDA Graph layer for the qualified Medium runtime.

The topology guard, neighbor preparation, integrator and host observables stay
outside capture. This deliberately captures the model/force path only.
"""

from build_unified import once


HEADER = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
thread_local bool mlip_graph_capturing=false;
static void graph_check(cudaError_t code, const char* operation) {
  if (code!=cudaSuccess)
    throw std::runtime_error(std::string("CUDA Graph ")+operation+": "+cudaGetErrorString(code));
}
struct UnifiedPairGraph {
  cudaGraphExec_t executable=nullptr;
  std::vector<const void*> pointers;
  std::uint64_t generation=0, captures=0, replays=0, builds=0;
  void discard() {
    if (executable) graph_check(cudaGraphExecDestroy(executable),"destroy");
    executable=nullptr;
  }
  ~UnifiedPairGraph() {
    if (executable) cudaGraphExecDestroy(executable);
    std::fprintf(stderr,"MLIP_GRAPH_STATS captures=%llu replays=%llu topology_builds=%llu\n",
      (unsigned long long)captures,(unsigned long long)replays,(unsigned long long)builds);
  }
};
static std::unordered_map<const void*,UnifiedPairGraph> unified_pair_graphs;
'''

BEGIN = r'''
  static const bool graph_requested=unified_option("MLIP_GRAPH_REPLAY");
  if (graph_requested && (!std::is_same_v<Precision,float> || !use_flat ||
      comm->nprocs!=1 || domain->triclinic || mace->has_field_coupling ||
      execution_timing_enabled || paper_speed_m1.empty() || !stable_execution ||
      execution_space!=Device))
    error->all(FLERR,"MLIP Graph requires single-rank FP32 CUDA direct-speed, fixed orthogonal inner edges, no field/timing");
  const bool graph_eligible=graph_requested && eflag_global && vflag_global &&
      !eflag_atom && !vflag_atom && !rebuild_topology;
  auto stream=Kokkos::Cuda().cuda_stream();
  UnifiedPairGraph* graph_state=graph_requested ? &unified_pair_graphs[this] : nullptr;
  if (graph_state && !graph_eligible) {
    graph_state->discard();
    if (rebuild_topology) ++graph_state->builds;
  }
  if (graph_eligible) {
    auto& buffer=energy_virial_buffers<DeviceType>()[this];
    std::vector<const void*> pointers={x.data(),f.data(),type.data(),tag.data(),
      node_indices.data(),xyz.data(),r.data(),mlip_flat_edge_atoms.data(),
      buffer.gpu.data(),num_neigh.data(),first_neigh.data(),neigh_indices.data(),
      mace->node_forces.data(),mace->node_energies.data()};
    if (graph_state->generation!=execution_graph_generation || graph_state->pointers!=pointers)
      graph_state->discard();
    graph_state->pointers=std::move(pointers);
    graph_state->generation=execution_graph_generation;
    if (graph_state->executable) {
      graph_check(cudaGraphLaunch(graph_state->executable,stream),"replay");
      typename DeviceType::execution_space space;
      Kokkos::deep_copy(space,buffer.host,buffer.gpu);
      space.fence("Read graph energy and virial");
      eng_vdwl+=buffer.host(0);
      for (int k=0;k<6;++k) virial[k]+=buffer.host(k+1);
      ++graph_state->replays;
      ++mlip_flat_refreshes;
      ++execution_geometry_refresh_count;
      ++execution_geometry_only_update_count;
      if (unified_option("MLIP_GRAPH_AUDIT"))
        std::fprintf(stderr,"MLIP_GRAPH_REPLAY step=%lld generation=%llu\n",
          (long long)update->ntimestep,(unsigned long long)execution_graph_generation);
      return;
    }
    graph_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin");
    mlip_graph_capturing=true;
  }
'''

END = r'''
    if (graph_eligible) {
      cudaGraph_t graph=nullptr;
      const auto capture_result=cudaStreamEndCapture(stream,&graph);
      mlip_graph_capturing=false;
      graph_check(capture_result,"end");
      size_t nodes=0;
      graph_check(cudaGraphGetNodes(graph,nullptr,&nodes),"inspect");
      const auto instantiate_result=cudaGraphInstantiate(&graph_state->executable,graph,0);
      cudaGraphDestroy(graph);
      graph_check(instantiate_result,"instantiate");
      graph_check(cudaGraphLaunch(graph_state->executable,stream),"first launch");
      if (!graph_state->captures)
        std::fprintf(stderr,"MLIP_GRAPH_CAPTURE nodes=%zu scope=pair\n",nodes);
      ++graph_state->captures;
    }
'''


def pair_graph_source(source):
    source = once(source,"using namespace LAMMPS_NS;",HEADER+"\nusing namespace LAMMPS_NS;")
    source = once(source,"  inner_references<DeviceType>().erase(this);",
                  "  unified_pair_graphs.erase(this);\n  inner_references<DeviceType>().erase(this);")
    source = once(source,'    static const bool reuse=unified_option("MLIP_REUSE_EV");',
                  '    static const bool reuse=unified_option("MLIP_REUSE_EV") || unified_option("MLIP_GRAPH_REPLAY");')
    anchor = '  const char* edge_kernel_label = rebuild_topology'
    source = once(source,anchor,BEGIN+anchor)
    anchor = '    Kokkos::View<double*,Kokkos::HostSpace> host;\n    if (reuse) {'
    return once(source,anchor,END+anchor)


def evaluate_graph_source(source):
    source = 'extern thread_local bool mlip_graph_capturing;\n'+source
    return once(source,'        factorized_execution_space.fence("Execution R1 energy and force evaluation");',
                '        if (!mlip_graph_capturing) factorized_execution_space.fence("Execution R1 energy and force evaluation");')


def m1_graph_source(source):
    return once(source,'        if (generated_capture_scale_adjoint)\n            Kokkos::deep_copy(',
                '        if (generated_capture_scale_adjoint)\n            Kokkos::deep_copy(execution_space,')
