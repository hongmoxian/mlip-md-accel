"""Optional exact permutation of cached edges at topology rebuilds only."""
from build_unified import once


def pair_source(source):
    key='''  if (stable_execution)
    execution_geometry_refresh_count += 1.0;'''
    insertion='''  // Reorder complete edge records together. The force graph and geometric
  // validity criterion are unchanged; sorting occurs outside graph capture.
  static const int edge_order=[](){
    const char* value=std::getenv("MLIP_EDGE_ORDER");
    if(!value || !std::strcmp(value,"0"))return 0;
    if(!std::strcmp(value,"1"))return 1;
    if(!std::strcmp(value,"2"))return 2;
    throw std::invalid_argument("MLIP_EDGE_ORDER must be 0, 1 (radius), or 2 (species/radius)");
  }();
  if(edge_order && !use_flat)
    error->all(FLERR,"MLIP edge ordering requires cached flat edge geometry");
  if(edge_order && rebuild_topology) {
    int max_degree=0;
    Kokkos::parallel_reduce("MLIP edge-order capacity",num_nodes,
      KOKKOS_LAMBDA(const int node,int& value){
        if(num_neigh(node)>value)value=num_neigh(node);
      },Kokkos::Max<int>(max_degree));
    if(max_degree>256)
      error->all(FLERR,"MLIP experimental edge-order capacity exceeded (256 neighbors)");
    using Policy=Kokkos::TeamPolicy<>;
    using Member=typename Policy::member_type;
    using Scratch=typename Member::scratch_memory_space;
    using Indices=Kokkos::View<int*,Scratch,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using Radii=Kokkos::View<double*,Scratch,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const size_t scratch=2*Indices::shmem_size(256)+Radii::shmem_size(256);
    const auto atoms_for_edge=mlip_flat_edge_atoms;
    const int mode=edge_order;
    Kokkos::parallel_for("MLIP sort complete cached edges",Policy(num_nodes,256).set_scratch_size(0,Kokkos::PerTeam(scratch)),
      KOKKOS_LAMBDA(const Member& team){
        Indices permutation(team.team_scratch(0),256),species(team.team_scratch(0),256);
        Radii keys(team.team_scratch(0),256);
        const int node=team.league_rank(),lane=team.team_rank();
        const int begin=first_neigh(node),count=num_neigh(node);
        permutation(lane)=lane;
        species(lane)=lane<count ? (mode==2 ? neigh_types(begin+lane) : 0) : 2147483647;
        keys(lane)=lane<count ? r(begin+lane) : 1e300;
        team.team_barrier();
        for(int level=2;level<=256;level*=2) {
          for(int distance=level/2;distance>0;distance/=2) {
            const int peer=lane^distance;
            if(peer>lane) {
              const int ta=species(lane),tb=species(peer),ia=permutation(lane),ib=permutation(peer);
              const double ra=keys(lane),rb=keys(peer);
              const bool greater=ta>tb || (ta==tb && (ra>rb || (ra==rb && ia>ib)));
              const bool less=ta<tb || (ta==tb && (ra<rb || (ra==rb && ia<ib)));
              if((lane&level) ? less : greater) {
                species(lane)=tb;species(peer)=ta;
                permutation(lane)=ib;permutation(peer)=ia;
                keys(lane)=rb;keys(peer)=ra;
              }
            }
            team.team_barrier();
          }
        }
        int neighbor=0,kind=0,atom_i=0,atom_j=0;
        double radius=0,dx=0,dy=0,dz=0;
        if(lane<count) {
          const int from=begin+permutation(lane);
          neighbor=neigh_indices(from);kind=neigh_types(from);radius=r(from);
          dx=xyz(3*from);dy=xyz(3*from+1);dz=xyz(3*from+2);
          atom_i=atoms_for_edge(from,0);atom_j=atoms_for_edge(from,1);
        }
        team.team_barrier();
        if(lane<count) {
          const int to=begin+lane;
          neigh_indices(to)=neighbor;neigh_types(to)=kind;r(to)=radius;
          xyz(3*to)=dx;xyz(3*to+1)=dy;xyz(3*to+2)=dz;
          atoms_for_edge(to,0)=atom_i;atoms_for_edge(to,1)=atom_j;
        }
      });
    if(mlip_flat_builds==1)
      utils::logmesg(lmp,"MLIP_EDGE_ORDER mode={} max_degree={}\\n",edge_order,max_degree);
  }
'''
    return once(source,key,insertion+key)
