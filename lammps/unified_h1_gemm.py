"""Optional full-FP32 cuBLAS H1 channel maps; no TF32 or model change."""
from build_unified import once

HEADER=r'''
#include <cstdlib>
#include <cstring>
#include <cstdio>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cublas_v2.h>
namespace {
bool unified_h1_gemm_enabled() {
  static const bool enabled=[](){
    const char* value=std::getenv("MLIP_H1_GEMM");
    if(!value || !std::strcmp(value,"0"))return false;
    if(!std::strcmp(value,"1"))return true;
    throw std::invalid_argument("MLIP_H1_GEMM must be 0 or 1");
  }();
  return enabled;
}
void unified_blas_check(cublasStatus_t status,const char* what) {
  if(status!=CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("H1 cuBLAS ")+what+" failed: "+std::to_string(int(status)));
}
struct UnifiedH1Handle {
  cublasHandle_t handle=nullptr;
  cudaStream_t stream=nullptr;
  bool initialized=false;
  ~UnifiedH1Handle(){if(handle)cublasDestroy(handle);}
};
template<class Input,class Weight,class Output>
void unified_h1_map(const Kokkos::DefaultExecutionSpace& space,int nodes,int lmax,int channels,
                    Input input,Weight weights,Output output) {
  if(!nodes)return;
  if(channels!=128 || input.stride(2)!=1 || output.stride(2)!=1 ||
     weights.stride(2)!=1 || weights.stride(1)!=size_t(channels) ||
     input.stride(1)!=size_t(channels) || output.stride(1)!=size_t(channels))
    throw std::invalid_argument("H1 cuBLAS requires contiguous FP32 Medium channels");
  static thread_local UnifiedH1Handle context;
  const auto stream=space.cuda_stream();
  if(!context.initialized) {
    unified_blas_check(cublasCreate(&context.handle),"create");
    unified_blas_check(cublasSetMathMode(context.handle,CUBLAS_PEDANTIC_MATH),"FP32 math mode");
    unified_blas_check(cublasSetPointerMode(context.handle,CUBLAS_POINTER_MODE_HOST),"host scalars");
    unified_blas_check(cublasSetStream(context.handle,stream),"stream");
    context.stream=stream;context.initialized=true;
    std::fprintf(stderr,"MLIP_H1_GEMM enabled precision=FP32-pedantic\n");
  } else if(context.stream!=stream) {
    unified_blas_check(cublasSetStream(context.handle,stream),"stream");context.stream=stream;
  }
  const float alpha=1.0f,beta=0.0f;
  for(int l=0;l<=lmax;++l) {
    // C^T = W^T A^T. Each batch is one m component; adjacent components
    // have disjoint channel rows even though their strided spans overlap.
    unified_blas_check(cublasSgemmStridedBatched(context.handle,CUBLAS_OP_N,CUBLAS_OP_N,
      channels,nodes,channels,&alpha,
      weights.data()+l*weights.stride(0),channels,0,
      input.data()+l*l*input.stride(1),int(input.stride(0)),input.stride(1),
      &beta,output.data()+l*l*output.stride(1),int(output.stride(0)),output.stride(1),2*l+1),"strided batched map");
  }
}
}
#endif
'''


def source(code):
    anchor='using Kokkos::ALL;'
    code=once(code,anchor,HEADER+'\n'+anchor)
    for signature,label,arguments in [
        ('void MACEKokkos<Precision>::compute_H1(', 'compute_H1','M0,H1_weights,H1'),
        ('void MACEKokkos<Precision>::reverse_H1_fused(', 'reverse_H1','H1_adj,H1_weights_trans,M0_adj')]:
        left=code.index(signature);right=code.index('\ntemplate <typename Precision>',left+len(signature))
        body=code[left:right]
        key='    if constexpr (std::is_same_v<\n            typename Kokkos::DefaultExecutionSpace::memory_space,'
        insert=f'''#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr(std::is_same_v<Precision,float>) {{
        if(unified_h1_gemm_enabled()) {{
            unified_h1_map(execution_space,num_nodes,L_max,channels,{arguments});
            complete_device_stage("MACEKokkos::{label}");
            return;
        }}
    }}
#endif

'''
        body=once(body,key,insert+key);code=code[:left]+body+code[right:]
    return code
