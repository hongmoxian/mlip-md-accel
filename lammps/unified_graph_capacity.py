"""Experimental fixed-capacity Pair Graph, with device-side active edge bounds.

No CUDA module ABI changes: receiver kernels already read device CSR degrees.
Only geometry and retained spherical harmonics need a new device active bound.
The model sees constant capacity extents; inactive slots never enter a receiver
row. This is restricted to the qualified FP32 local direct/half-edge path.
"""
from build_unified import once


OPTIONS = r'''
static int mlip_capacity_mode() {
  static const int mode=[](){
    const char* p=std::getenv("MLIP_GRAPH_CAPACITY");
    if(!p || !std::strcmp(p,"0"))return 0;
    if(!std::strcmp(p,"1"))return 1;
    if(!std::strcmp(p,"2"))return 2;
    throw std::invalid_argument("MLIP_GRAPH_CAPACITY must be 0, 1 (reserve), or 2 (dynamic)");
  }();return mode;
}
'''

HEADER = r'''
// A captured kernel receives this device pointer, never the host active count.
thread_local const int* mlip_dynamic_edge_count=nullptr;
struct MlipCapacityState {
  Kokkos::View<int*> active;
  int capacity=0,nodes=0,min_edges=2147483647,max_edges=0;
  unsigned long long growths=0,rebuilds=0,cross_replays=0,address_fallbacks=0,layout_fallbacks=0;
  bool warm=false;
  std::vector<int> captured_types;
  ~MlipCapacityState() {
    std::fprintf(stderr,"MLIP_CAPACITY_STATS capacity=%d growths=%llu rebuilds=%llu cross_replays=%llu address_fallbacks=%llu layout_fallbacks=%llu min_edges=%d max_edges=%d\n",
      capacity,growths,rebuilds,cross_replays,address_fallbacks,layout_fallbacks,min_edges,max_edges);
  }
};
static std::unordered_map<const void*,MlipCapacityState> mlip_capacity_states;
static double mlip_capacity_margin() {
  static const double margin=[](){
    const char* p=std::getenv("MLIP_GRAPH_CAPACITY_MARGIN");
    if(!p)return 1.25;
    char* end=nullptr;const double value=std::strtod(p,&end);
    if(!end || *end || !std::isfinite(value) || value<1.0 || value>2.0)
      throw std::invalid_argument("MLIP_GRAPH_CAPACITY_MARGIN must be in [1,2]");
    return value;
  }();return margin;
}
template<class M> static void mlip_model_pointers(M* m,std::vector<const void*>& p) {
  // Topology/result/geometry bundles may be replaced by graph preparation.
  // Node workspaces are also checked before every replay. H2's private BLAS
  // scratch is a function of node count and fixed model species count; a node
  // count change forces an uncaptured warmup before these pointers are saved.
  const void* values[]={
    m->execution_prepared_node_types.data(),m->execution_prepared_feature_types.data(),
    m->execution_prepared_num_neigh.data(),m->execution_prepared_neigh_indices.data(),
    m->execution_prepared_neigh_types.data(),m->streamed_first_neigh.data(),
    m->execution_edge_receivers.data(),m->execution_direct_source_offsets.data(),
    m->execution_direct_source_edges.data(),m->execution_prepared_receiver_feature_indices.data(),
    m->Y.data(),m->Y_grad.data(),m->Y_grad_shuffled.data(),
    m->A0.data(),m->A0_adj.data(),m->M0.data(),m->M0_adj.data(),
    m->H1.data(),m->H1_adj.data(),m->A1.data(),m->A1_adj.data(),
    m->M1.data(),m->M1_adj.data(),m->H2.data(),m->H2_adj.data(),
    m->standard_r0_density_state.data(),m->node_forces.data(),m->node_energies.data(),
    m->h1_affine_M0_scalar.data(),m->h1_affine_M0_direct_adj.data()};
  p.insert(p.end(),std::begin(values),std::end(values));
}
'''

RESERVE = r'''
  const int capacity_mode=mlip_capacity_mode();
  static const bool topology_reuse=unified_option("MLIP_GRAPH_TOPOLOGY_REUSE");
  if (topology_reuse && (capacity_mode!=2 || !unified_option("MLIP_GRAPH_REPLAY")))
    error->all(FLERR,"MLIP topology replay requires dynamic capacity and Pair Graph");
  if (capacity_mode && (!std::is_same_v<Precision,float> || !use_flat ||
      comm->nprocs!=1 || domain->triclinic || mace->has_field_coupling ||
      execution_timing_enabled || paper_speed_m1.empty() || !stable_execution ||
      execution_space!=Device || unified_option("MLIP_MD_GRAPH") ||
      !unified_option("MLIP_DEVICE_GRAPH") || mlip_half_edge_mode()!=1))
    error->all(FLERR,"MLIP capacity requires qualified single-rank FP32 local half-edge Pair path (MD Graph disabled)");
  // init_style already validates the half-edge/reciprocal module markers.
  // Do not reopen and scan the CUDA artifact inside the MD step.
  auto* capacity_state=capacity_mode ? &mlip_capacity_states[this] : nullptr;
  int reserved_edges=num_edges;
  if (capacity_state) {
    auto& cs=*capacity_state;
    if (!cs.active.data()) cs.active=Kokkos::View<int*>("MLIP active edge count",1);
    if (num_edges>cs.capacity || num_nodes!=cs.nodes) {
      unified_pair_graphs[this].discard();
      cs.warm=false;
      if(num_edges>cs.capacity) {
        const double planned=std::ceil(double(num_edges)*mlip_capacity_margin());
        if(planned>double(2147483647))error->all(FLERR,"MLIP edge capacity exceeds int range");
        cs.capacity=int(planned);++cs.growths;
      }
      cs.nodes=num_nodes;
    }
    reserved_edges=cs.capacity;
    // Reserve every native graph, geometry and result allocation consistently.
    mace->execution_planned_edges=std::max(mace->execution_planned_edges,reserved_edges);
    mace->execution_geometry_planned_capacity_edges=std::max(
      mace->execution_geometry_planned_capacity_edges,reserved_edges);
    if(rebuild_topology) {
      Kokkos::deep_copy(typename DeviceType::execution_space(),cs.active,num_edges);
      ++cs.rebuilds;cs.min_edges=std::min(cs.min_edges,num_edges);cs.max_edges=std::max(cs.max_edges,num_edges);
      if(unified_option("MLIP_GRAPH_AUDIT"))
        std::fprintf(stderr,"MLIP_ACTIVE_EDGES step=%lld active=%d capacity=%d growths=%llu\n",
          (long long)update->ntimestep,num_edges,cs.capacity,cs.growths);
    }
  }
  mlip_dynamic_edge_count=capacity_mode==2 ? capacity_state->active.data() : nullptr;
  const int model_edges=capacity_mode==2 ? reserved_edges : num_edges;
  const auto active_edge_count=capacity_state ? capacity_state->active : Kokkos::View<int*>();
'''


def pair_source(code):
    code = once(code, 'static std::unordered_map<const void*,UnifiedPairGraph> unified_pair_graphs;',
                'static std::unordered_map<const void*,UnifiedPairGraph> unified_pair_graphs;\n'+OPTIONS+HEADER)
    code = once(code, '  unified_pair_graphs.erase(this);',
                '  unified_pair_graphs.erase(this);\n  mlip_capacity_states.erase(this);\n  mlip_dynamic_edge_count=nullptr;')
    # Restrict modifications to local execution, not the distributed pair path.
    start=code.index('  // neigh_indices, neigh_types, xyz, and r',code.index('bool rebuild_topology'))
    end=code.index('  // With the graph already on device',start)
    body=code[start:end]
    body=RESERVE+body
    body=once(body,'std::size_t(3)*static_cast<std::size_t>(num_edges)',
              'std::size_t(3)*static_cast<std::size_t>(model_edges)')
    for name in ('neigh_indices','neigh_types','r'):
        body=once(body,f'if ({name}.size() < num_edges) Kokkos::realloc({name}, num_edges);',
                  f'if ({name}.size() < reserved_edges) Kokkos::realloc({name}, reserved_edges);')
    body=once(body,'if (xyz.size() < xyz_extent) Kokkos::realloc(xyz, xyz_extent);',
              'if (xyz.size() < 3*std::size_t(reserved_edges)) Kokkos::realloc(xyz, 3*std::size_t(reserved_edges));')
    body=body.replace('Kokkos::make_pair(0,num_edges));','Kokkos::make_pair(0,model_edges));')
    body=once(body,'mlip_flat_edge_atoms.extent(0) < static_cast<std::size_t>(num_edges)',
              'mlip_flat_edge_atoms.extent(0) < static_cast<std::size_t>(reserved_edges)')
    body=once(body,'Kokkos::realloc(mlip_flat_edge_atoms, num_edges);',
              'Kokkos::realloc(mlip_flat_edge_atoms, reserved_edges);')
    # Separate preparation from force evaluation. All rebuild work precedes capture.
    left=body.index('  static const bool graph_requested=');right=body.index('  const char* edge_kernel_label',left)
    begin=body[left:right];body=body[:left]+body[right:]
    left=body.index('  if (use_flat && !rebuild_topology) {')
    right=body.index('  Kokkos::parallel_for(edge_kernel_label,',left)
    refresh=body[left:right]
    assert refresh.endswith('  } else {\n')
    refresh=refresh[:-len(' else {\n')]+'\n'
    refresh=refresh.replace('if (use_flat && !rebuild_topology)', 'if (use_flat && (!rebuild_topology || topology_reuse))')
    refresh=refresh.replace('"MLIP::refresh_flat_edge_geometry", num_edges,','"MLIP::refresh_flat_edge_geometry", model_edges,')
    refresh=once(refresh,'      KOKKOS_LAMBDA (const int edge) {',
                 '      KOKKOS_LAMBDA (const int edge) {\n        if (capacity_mode==2 && edge>=active_edge_count(0)) return;')
    body=body[:left]+'  if (!use_flat || rebuild_topology) {\n'+body[right:]
    left=body.index('  if (stable_execution)\n    execution_geometry_refresh_count')
    right=body.index('    if (mace->has_field_coupling)',left)
    preparation=body[left:right]
    preparation=once(preparation,'  if (stable_execution) {\n    if (rebuild_topology) {',
                     '  if (stable_execution && rebuild_topology) {')
    preparation=once(preparation,'      execution_graph_rebuild_count += 1.0;\n    }',
                     '      execution_graph_rebuild_count += 1.0;\n  }')
    counters='''  if (stable_execution)
    execution_geometry_refresh_count += 1.0;
  if (stable_execution && !rebuild_topology)
    execution_geometry_only_update_count += 1.0;
'''
    preparation=once(preparation,counters,'')
    # Zero inactive geometry; CSR rows still contain only actual edges.
    preparation=r'''
  if(capacity_mode==2 && rebuild_topology) {
    const bool poison=unified_option("MLIP_GRAPH_POISON_TAIL");
    Kokkos::parallel_for("MLIP inactive capacity slots",reserved_edges-num_edges,
      KOKKOS_LAMBDA(const int k) {
        const int e=num_edges+k;
        neigh_indices(e)=poison ? 2147483647 : 0;
        neigh_types(e)=poison ? 2147483647 : node_types(0);
        r(e)=r_cut;xyz(3*e)=r_cut;xyz(3*e+1)=0;xyz(3*e+2)=0;
      });
  }
'''+preparation
    begin=once(begin,'!eflag_atom && !vflag_atom && !rebuild_topology && (!md_requested || md);',
               '!eflag_atom && !vflag_atom && (!rebuild_topology || topology_reuse) &&\n      (!capacity_state || capacity_state->warm) && (!md_requested || md);')
    begin=once(begin,'    if (rebuild_topology) ++graph_state->builds;','')
    begin=once(begin,'  if (graph_state && !graph_eligible) {',
               '  if (graph_state && rebuild_topology) ++graph_state->builds;\n  if (graph_state && !graph_eligible) {')
    left=begin.index('    if (graph_state->generation!=execution_graph_generation')
    right=begin.index('    graph_state->pointers=std::move(pointers);',left)
    begin=begin[:left]+r'''
    if(topology_reuse) mlip_model_pointers(mace.get(),pointers);
    const bool layout_changed=topology_reuse &&
      capacity_state->captured_types!=mace->execution_prepared_node_types_host;
    const bool addresses_changed=graph_state->pointers!=pointers;
    if ((!topology_reuse && graph_state->generation!=execution_graph_generation) || addresses_changed ||
        layout_changed || graph_state->dt!=update->dt || graph_state->md!=md) {
      if(graph_state->executable && capacity_state) {
        if(addresses_changed)++capacity_state->address_fallbacks;
        if(layout_changed)++capacity_state->layout_fallbacks;
      }
      graph_state->discard();
    }
    const bool cross_generation=graph_state->generation!=execution_graph_generation;
    if(topology_reuse) capacity_state->captured_types=mace->execution_prepared_node_types_host;
'''+begin[right:]
    begin=once(begin,'      graph_check(cudaGraphLaunch(graph_state->executable,stream),"replay");',r'''
      if(topology_reuse) {
        mace->model_evaluation_graph_generation=execution_graph_generation;
        mace->begin_factorized_production_evaluation();
      }
      graph_check(cudaGraphLaunch(graph_state->executable,stream),"replay");''')
    begin=once(begin,'      ++graph_state->replays;',r'''
      if(topology_reuse) {
        mace->complete_factorized_prepared_evaluation(execution_graph_generation);
        if(cross_generation)++capacity_state->cross_replays;
      }
      ++graph_state->replays;''')
    begin=once(begin,'      ++execution_geometry_only_update_count;',
               '      if (!rebuild_topology) ++execution_geometry_only_update_count;')
    left=body.index('  if (stable_execution)\n    execution_geometry_refresh_count')
    right=body.index('    if (mace->has_field_coupling)',left)
    body=body[:left]+preparation+begin+refresh+counters+'\n  if (stable_execution) {\n'+body[right:]
    code=code[:start]+body+code[end:]
    # Mark warmed only after an ordinary full force evaluation has allocated scratch.
    code=once(code,'  // With the graph already on device',
              '  if(capacity_state) capacity_state->warm=true;\n\n  // With the graph already on device')
    return code


def lifecycle_source(code):
    code=once(code,'namespace {','namespace {\n'+OPTIONS)
    left=code.index('std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph_device(')
    right=code.index('\ntemplate <typename Precision>',left+20)
    body=code[left:right]
    body=once(body,'        if (counted != num_edges)',
              '        const bool padded=mlip_capacity_mode()==2;\n        if (counted>num_edges || (!padded && counted!=num_edges))')
    body=once(body,'Range(space,0,num_edges),','Range(space,0,int(counted)),')
    body=once(body,'        select_low_memory_policy_for_graph(num_nodes, num_nodes, num_edges, degrees);',r'''
        const int reserved_edges=execution_planned_edges;
        select_low_memory_policy_for_graph(num_nodes, num_nodes, num_edges, degrees);
        if(mlip_capacity_mode()) {
            execution_planned_edges=std::max(execution_planned_edges,reserved_edges);
            execution_geometry_planned_capacity_edges=std::max(
                execution_geometry_planned_capacity_edges,reserved_edges);
            execution_active_edges=int(counted);
        }''')
    body=once(body,'std::vector<int> chunk_offsets(chunks+1,num_edges);',
              'std::vector<int> chunk_offsets(chunks+1,int(counted));')
    body=once(body,'num_nodes,num_edges,static_cast<unsigned long long>(factorized_prepared_graph_generation)',
              'num_nodes,int(counted),static_cast<unsigned long long>(factorized_prepared_graph_generation)')
    return code[:left]+body+code[right:]


def first_source(code):
    header=r'''
extern thread_local const int* mlip_dynamic_edge_count;
template<int LMax,class S,class X,class R,class Y>
static void mlip_dynamic_harmonics(const S& space,const X& xyz,const R& r,
                                  double cutoff,const Y& values,int capacity) {
  const auto* active=mlip_dynamic_edge_count;
  if(!active) {
    symmetrix::launch_spherical_harmonic_values_from_directions<LMax>(space,xyz,r,cutoff,values,capacity);
    return;
  }
  using Precision=typename Y::non_const_value_type;
  constexpr int width=(LMax+1)*(LMax+1);
  Kokkos::parallel_for("MLIP dynamic spherical harmonic values",Kokkos::RangePolicy<S>(space,0,capacity),
    KOKKOS_LAMBDA(const int e) {
      if(e>=active[0])return;
      Precision* output=values.data()+std::size_t(e)*width;
      if(!(r(e)<cutoff)) {for(int k=0;k<width;++k)output[k]=Precision(0);return;}
      const Precision direction[3]={Precision(xyz(3*std::size_t(e))),
        Precision(xyz(3*std::size_t(e)+1)),Precision(xyz(3*std::size_t(e)+2))};
      symmetrix::normalized_spherical_harmonic_values_from_direction<LMax>(direction,output);
    });
}
'''
    count=code.count('symmetrix::launch_spherical_harmonic_values_from_directions<3>(')
    if count!=2:raise ValueError('Unexpected retained-Y implementation')
    code=code.replace('symmetrix::launch_spherical_harmonic_values_from_directions<3>(',
                      'mlip_dynamic_harmonics<3>(')
    at=code.index('template <typename Precision>')
    return code[:at]+header+code[at:]
