"""Optional species/spatial ordering of internal receivers, preserving atom IDs."""
from build_unified import once


def pair_source(source):
    source='#include "Kokkos_Sort.hpp"\n'+source
    key='template<class D> struct EnergyVirialBuffer {'
    storage='''template<class D> struct UnifiedNodeOrder {
  Kokkos::View<int*,D> nodes;
  Kokkos::View<unsigned long long*,D> keys;
  const void* original=nullptr;
  long long neighbor_step=-1;
  int count=-1;
};
template<class D> auto& unified_node_orders() {
  static std::unordered_map<const void*,UnifiedNodeOrder<D>> orders;
  return orders;
}
'''
    source=once(source,key,storage+key)
    source=once(source,'  inner_references<DeviceType>().erase(this);','  inner_references<DeviceType>().erase(this);\n  unified_node_orders<DeviceType>().erase(this);')
    left=source.index('void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_no_domain_decomposition(')
    right=source.index('\n  auto map_style = atom->map_style;',left)
    insertion='''
  static const int node_order=[](){
    const char* value=std::getenv("MLIP_NODE_ORDER");
    if(!value || !std::strcmp(value,"0"))return 0;
    if(!std::strcmp(value,"1"))return 1;
    if(!std::strcmp(value,"2"))return 2;
    throw std::invalid_argument("MLIP_NODE_ORDER must be 0, 1 (species), or 2 (species/Morton)");
  }();
  if(node_order) {
    if(!mlip_flat_geometry || comm->nprocs!=1 || domain->dimension!=3 || domain->triclinic ||
        !domain->xperiodic || !domain->yperiodic || !domain->zperiodic || execution_space!=Device ||
        atom->nlocal>=1048576 || atom->ntypes>=16384)
      error->all(FLERR,"MLIP node ordering requires single-rank fixed orthogonal periodic GPU execution, fewer than 2^20 local atoms and 2^14 types");
    auto& order=unified_node_orders<DeviceType>()[this];
    const int count=k_list->inum;
    if(order.count!=count || order.original!=d_ilist.data() ||
        order.neighbor_step!=neighbor->lastcall || neighbor->ago==0) {
      if(order.nodes.extent(0)!=size_t(count)) {
        Kokkos::realloc(order.nodes,count);Kokkos::realloc(order.keys,count);
      }
      const auto original=d_ilist;
      const auto keys=order.keys;
      const auto sorted=order.nodes;
      const int mode=node_order;
      const double xlo=domain->boxlo[0],ylo=domain->boxlo[1],zlo=domain->boxlo[2];
      const double ix=1.0/domain->xprd,iy=1.0/domain->yprd,iz=1.0/domain->zprd;
      Kokkos::parallel_for("MLIP internal node-order keys",count,KOKKOS_LAMBDA(const int row){
        const int i=original(row);
        unsigned long long position=row;
        if(mode==2) {
          double u[3]={(x(i,0)-xlo)*ix,(x(i,1)-ylo)*iy,(x(i,2)-zlo)*iz};
          unsigned int cell[3];
          for(int axis=0;axis<3;++axis) {
            u[axis]-=floor(u[axis]);
            const unsigned int bin=static_cast<unsigned int>(u[axis]*1024);
            cell[axis]=bin<1024 ? bin : 1023;
          }
          position=0;
          for(int bit=0;bit<10;++bit)
            for(int axis=0;axis<3;++axis)
              position|=static_cast<unsigned long long>((cell[axis]>>bit)&1)<<(3*bit+axis);
        }
        keys(row)=(static_cast<unsigned long long>(type(i))<<50) | (position<<20) | i;
      });
      Kokkos::sort(order.keys);
      Kokkos::parallel_for("MLIP internal node-order permutation",count,KOKKOS_LAMBDA(const int row){
        sorted(row)=static_cast<int>(keys(row)&1048575ULL);
      });
      if(unified_option("MLIP_NODE_ORDER_AUDIT")) {
        unsigned long long physical_tag_hash=0;
        Kokkos::parallel_reduce("MLIP audit physical atom order",count,
          KOKKOS_LAMBDA(const int row,unsigned long long& value){
            const int i=original(row);
            value+=static_cast<unsigned long long>(i+1)*static_cast<unsigned long long>(tag(i));
          },physical_tag_hash);
        std::fprintf(stderr,"MLIP_NODE_ORDER_AUDIT step=%lld physical_tag_hash=%llu\\n",
          static_cast<long long>(update->ntimestep),physical_tag_hash);
      }
      if(order.count<0)utils::logmesg(lmp,"MLIP_NODE_ORDER mode={} count={}\\n",node_order,count);
      order.count=count;order.original=d_ilist.data();order.neighbor_step=neighbor->lastcall;
    }
    d_ilist=order.nodes;
  }
'''
    return source[:right]+insertion+source[right:]
