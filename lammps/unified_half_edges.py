"""Experimental cached reciprocal edge schedule, built only at topology changes.

The two existing source-schedule arrays are repurposed only when a matching
reciprocal CUDA module is explicitly selected. Their allocations retain the
original extent; offsets delimit the initialized half-edge prefix.
"""
from build_unified import once

OPTION = '''
static int mlip_half_edge_mode() {
  static const int mode=[](){
    const char* p=std::getenv("MLIP_NEXT_HALF_EDGES");
    if(!p || !std::strcmp(p,"0")) return 0;
    if(!std::strcmp(p,"1")) return 1;
    if(!std::strcmp(p,"2")) return 2;
    throw std::invalid_argument("MLIP_NEXT_HALF_EDGES must be 0, 1, or 2");
  }();
  return mode;
}
'''

def pair_source(source):
    source=once(source,'static bool unified_module_marker(',OPTION+'\nstatic bool unified_module_marker(')
    key='void PairSymmetrixMACEKokkos<DeviceType, Precision>::init_style()\n{'
    checks='''
  const bool half_module=unified_module_marker(jit_device_artifact,"mlip_xl_r1_half_edges_v1");
  if (half_module != (mlip_half_edge_mode()!=0))
    error->all(FLERR,"MLIP cached half edges require both a matching module and MLIP_NEXT_HALF_EDGES");
  if (half_module && !unified_module_marker(jit_device_artifact,"mlip_xl_r1_reciprocal_v1"))
    error->all(FLERR,"MLIP cached half edges require the guarded reciprocal module");
  if (half_module) utils::logmesg(lmp,"MLIP_HALF_EDGES mode={} topology-cached\\n",mlip_half_edge_mode());
'''
    return once(source,key,key+checks)

def lifecycle_source(source):
    source=once(source,'namespace {','namespace {\n'+OPTION)
    left=source.index('        Kokkos::deep_copy(space,offsets,0);',source.index('"Validate local graph sources"'))
    end='        fill_ordered_source_edges(space,num_nodes,num_edges,neigh_indices,offsets,edges);'
    right=source.index(end,left)+len(end)
    old=source[left:right]
    new='''        const int half_mode=mlip_half_edge_mode();
        if (!half_mode) {
'''+old+'''
        } else {
            Kokkos::deep_copy(space,offsets,0);
            Kokkos::parallel_for("MLIP count cached reciprocal edges",Range(space,0,num_nodes),
                KOKKOS_LAMBDA(const int row) {
                    int count=0;
                    const int end=starts(row)+num_neigh(row);
                    for(int e=starts(row);e<end;++e) {
                        receivers(e)=row;
                        const int j=neigh_indices(e);
                        const bool reverse=half_mode==2 && ((row+j)&1);
                        count+=j!=row && ((j>row)!=reverse);
                    }
                    offsets(row+1)=count;
                });
            Kokkos::parallel_scan("MLIP scan cached reciprocal edges",Range(space,0,num_nodes+1),
                KOKKOS_LAMBDA(const int row,int& total,const bool final) {
                    total+=offsets(row);
                    if(final) offsets(row)=total;
                });
            Kokkos::parallel_for("MLIP fill cached reciprocal edges",Range(space,0,num_nodes),
                KOKKOS_LAMBDA(const int row) {
                    int write=offsets(row);
                    const int end=starts(row)+num_neigh(row);
                    for(int e=starts(row);e<end;++e) {
                        const int j=neigh_indices(e);
                        const bool reverse=half_mode==2 && ((row+j)&1);
                        if(j!=row && ((j>row)!=reverse)) edges(write++)=e;
                    }
                });
        }'''
    return source[:left]+new+source[right:]
