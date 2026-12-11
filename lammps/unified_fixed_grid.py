"""Native admission checks for experimental exact-layout/reciprocal modules."""
from build_unified import once


def r0_runtime_source(source):
    """Keep the R0 ABI/geometry checks, but admit matched FP32 SM80 grid sizes."""
    start=source.index('void MACEKokkos<Precision>::load_r0_device_module(')
    end=source.index('\ntemplate <typename Precision>',start+20)
    body=source[start:end]
    body=once(body,'''        const int expected_r0_persistent_blocks_per_compute_unit =
            schedule_expectation.persistent_blocks_per_compute_unit;''','''        const bool unified_r0_grid = std::is_same_v<Precision,float>
            && target == "sm_80" && num_channels == 128 && l_max == 3
            && schedule == "receiver-edge16";
        const int expected_r0_persistent_blocks_per_compute_unit = unified_r0_grid
            ? persistent_blocks_per_compute_unit
            : schedule_expectation.persistent_blocks_per_compute_unit;''')
    return source[:start]+body+source[end:]


def pair_scope_source(source):
    source='#include <fstream>\n#include <iterator>\n'+source
    source=once(source,'jit_r0_device_blocks_per_compute_unit != (std::is_same_v<Precision,float> ? 3 : 4) ||',
                '(jit_r0_device_blocks_per_compute_unit < 1 || jit_r0_device_blocks_per_compute_unit > 32) ||')
    source=once(source,'receiver-edge16 R0 at the generated block count and, if supplied, chunk32 M0 at 2 blocks/SM',
                'receiver-edge16 R0 with matching artifact blocks in [1,32] and, if supplied, chunk32 M0 at 2 blocks/SM')
    key='template<class D> struct EnergyVirialBuffer {'
    source=once(source,key,'''static bool unified_module_marker(const std::string& path,const char* marker) {
  if(path.empty()) return false;
  std::ifstream input(path,std::ios::binary);
  const std::string elf((std::istreambuf_iterator<char>(input)),{});
  return elf.find(marker)!=std::string::npos;
}
static double unified_inner_skin() {
  static const double value=[](){
    const char* p=std::getenv("MLIP_INNER_SKIN");
    if(!p)return 0.15;
    char* end=nullptr;
    const double result=std::strtod(p,&end);
    if(end==p || *end || !std::isfinite(result) || result<0.01 || result>1.0)
      throw std::invalid_argument("MLIP_INNER_SKIN must be a finite number in [0.01,1.0] Angstrom");
    return result;
  }();
  return value;
}
'''+key)
    source=once(source,'  const double skin = 0.15;','  const double skin = unified_inner_skin();')
    source=once(source,'"NATIVE54_XL inner buffer 0.15 A, {} directed edges\\n",num_edges',
                '"NATIVE54_XL inner buffer {} A, {} directed edges\\n",skin,num_edges')
    key='''void PairSymmetrixMACEKokkos<DeviceType, Precision>::init_style()
{'''
    insertion='''
  if (unified_module_marker(jit_device_artifact,"mlip_xl_r1_reciprocal_v1")) {
    const double half_box=0.5*std::min({domain->xprd,domain->yprd,domain->zprd});
    if (!std::is_same_v<Precision,float> || execution_space!=Device ||
        comm->nprocs!=1 || mode!="no_domain_decomposition" ||
        streamed_edges!="direct" || execution_profile!="speed" || paper_speed_m1.empty() ||
        !mlip_flat_geometry || !unified_option("MLIP_DEVICE_GRAPH") ||
        domain->dimension!=3 || domain->triclinic ||
        !domain->xperiodic || !domain->yperiodic || !domain->zperiodic ||
        !(mace->r_cut+unified_inner_skin()<half_box) || mace->has_field_coupling || mace->single_layer_readout)
      error->all(FLERR,"MLIP reciprocal R1 requires FP32 single-rank direct-speed, full local GPU graph, fixed orthogonal periodic cell, cutoff+inner skin below half box, and no field");
    utils::logmesg(lmp,"MLIP_RECIPROCAL_SCOPE local-full periodic-orthogonal half_box={} cutoff={}\\n",half_box,mace->r_cut);
  }
'''
    return once(source,key,key+insertion)
