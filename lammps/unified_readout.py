"""Optional warp-cooperative first readout, preserving double accumulation."""
from build_unified import once

def source(code):
    left=code.index('void MACEKokkos<Precision>::compute_readout_1(')
    right=code.index('\ntemplate <typename Precision>',left+20)
    b=code[left:right]
    key='    // atomic energies\n'
    addition=r'''#if defined(KOKKOS_ENABLE_CUDA)
    static const bool cooperative=[](){
        const char* p=std::getenv("MLIP_NEXT_READOUT");
        if(!p || !std::strcmp(p,"0"))return false;
        if(!std::strcmp(p,"1"))return true;
        throw std::invalid_argument("MLIP_NEXT_READOUT must be 0 or 1");
    }();
    if(cooperative) {
        if(!std::is_same_v<Precision,float> || num_channels!=128)
            throw std::invalid_argument("MLIP cooperative readout requires FP32 Medium");
        static bool announced=false;
        if(!announced){std::fprintf(stderr,"MLIP_COOPERATIVE_READOUT enabled\n");announced=true;}
        Kokkos::parallel_for("MLIP cooperative readout",Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space,0,num_nodes*32),KOKKOS_LAMBDA(const int index) {
                const int i=index/32,lane=index%32;
                double value=0.0;
                for(int k=lane;k<128;k+=32) {
                    value+=readout_1_weights(k)*H1(i,0,k);
                    if(seed_h1_adjoint)
                        H1_adj(i,0,k)=readout_1_weights(k)*(node_weights.extent(0)!=0 ? node_weights(i) : 1.0);
                }
#if defined(__CUDA_ARCH__)
                for(int offset=16;offset;offset/=2)
                    value+=__shfl_down_sync(0xffffffffu,value,offset);
#endif
                if(lane==0)node_energies(i)+=atomic_energies(node_types(i))+value;
            });
        return;
    }
#endif
'''
    return code[:left]+once(b,key,addition+key)+code[right:]
