"""Optional FP32 A1 maps on original strided tensors, without pack/unpack."""
from build_unified import once

HEADER=r'''
#include <cstdlib>
#include <cstring>
#include <cstdio>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cublas_v2.h>
namespace {
bool mlip_a1_direct() {
  static const bool enabled=[](){
    const char* p=std::getenv("MLIP_NEXT_A1_GEMM");
    if(!p || !std::strcmp(p,"0")) return false;
    if(!std::strcmp(p,"1")) return true;
    throw std::invalid_argument("MLIP_NEXT_A1_GEMM must be 0 or 1");
  }();
  return enabled;
}
void mlip_a1_check(cublasStatus_t s) {
  if(s!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("MLIP A1 direct cuBLAS failed");
}
struct MlipA1Context {
  cublasHandle_t h=nullptr;
  ~MlipA1Context(){if(h)cublasDestroy(h);}
};
template<class Input,class Weight,class Output>
void mlip_a1_map(const Kokkos::DefaultExecutionSpace& space,int nodes,int lmax,
                 Input input,Weight weights,Output output,bool reverse) {
  if(!nodes)return;
  if(input.stride(2)!=1 || output.stride(2)!=1 || input.stride(1)!=128 || output.stride(1)!=128)
    throw std::invalid_argument("MLIP A1 direct requires contiguous 128-channel rows");
  static thread_local MlipA1Context context;
  if(!context.h) {
    mlip_a1_check(cublasCreate(&context.h));
    mlip_a1_check(cublasSetMathMode(context.h,CUBLAS_PEDANTIC_MATH));
    mlip_a1_check(cublasSetPointerMode(context.h,CUBLAS_POINTER_MODE_HOST));
    std::fprintf(stderr,"MLIP_A1_DIRECT enabled FP32-pedantic reverse=%d\n",int(reverse));
  }
  mlip_a1_check(cublasSetStream(context.h,space.cuda_stream()));
  const float alpha=1.0f,beta=0.0f;
  int lme=0;
  for(int l=0;l<=lmax;++l) {
    const auto w=weights(l);
    const int k=reverse ? 128 : w.extent_int(0);
    const int m=reverse ? w.extent_int(1) : 128;
    if(w.stride(1)!=1 || w.stride(0)!=size_t(m) || k%128 || m%128)
      throw std::invalid_argument("MLIP A1 direct weight layout mismatch");
    const int input_start=reverse ? l*l*128 : lme*128;
    const int output_start=reverse ? lme*128 : l*l*128;
    mlip_a1_check(cublasSgemmStridedBatched(context.h,CUBLAS_OP_N,CUBLAS_OP_N,
      m,nodes,k,&alpha,w.data(),m,0,input.data()+input_start,int(input.stride(0)),k,
      &beta,output.data()+output_start,int(output.stride(0)),m,2*l+1));
    lme+=(2*l+1)*(reverse?m:k)/128;
  }
}
}
#endif
'''

def source(code):
    code=once(code,'using Kokkos::ALL;',HEADER+'\nusing Kokkos::ALL;')
    for signature,anchor,args in [
        ('void MACEKokkos<Precision>::compute_A1(',
         '    // These small fixed-l host contractions need no packing before BLAS.',
         'Phi1,A1_weights,A1,false'),
        ('void MACEKokkos<Precision>::reverse_A1_from(',
         '    // Keep device execution on the backend-portable batched team kernel.',
         'output_adjoint,A1_weights_trans,dPhi1,true')]:
        left=code.index(signature);right=code.index('\ntemplate <typename Precision>',left+len(signature))
        b=code[left:right]
        insertion='''#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr(std::is_same_v<Precision,float>) {
        if(mlip_a1_direct()) {
            if(A1_scaled || num_channels!=128 || l_max!=3 || !use_factorized_async_inference())
                throw std::invalid_argument("MLIP A1 direct requires unscaled FP32 Medium async execution");
            mlip_a1_map(factorized_execution_space,num_nodes,l_max,'''+args+''');
            if(completion_fence) factorized_execution_space.fence("MLIP A1 direct completion");
            return;
        }
    }
#endif
'''
        code=code[:left]+once(b,anchor,insertion+anchor)+code[right:]
    return code
