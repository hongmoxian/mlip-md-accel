"""Experimental FP32 H2 maps, grouped by the existing species node order."""
from build_unified import once

HEADER=r'''
#if defined(KOKKOS_ENABLE_CUDA)
namespace {
bool mlip_h2_enabled() {
  static const bool enabled=[](){
    const char* p=std::getenv("MLIP_NEXT_H2_GEMM");
    if(!p || !std::strcmp(p,"0"))return false;
    if(!std::strcmp(p,"1"))return true;
    throw std::invalid_argument("MLIP_NEXT_H2_GEMM must be 0 or 1");
  }();return enabled;
}
void mlip_h2_cuda(cudaError_t e) {
  if(e!=cudaSuccess)throw std::runtime_error(std::string("MLIP H2 CUDA: ")+cudaGetErrorString(e));
}
struct MlipH2Context {
  cublasHandle_t h=nullptr;
  float *a=nullptr,*b=nullptr,*weights=nullptr;
  size_t node_capacity=0,weight_capacity=0;
  ~MlipH2Context(){if(h)cublasDestroy(h);if(a)cudaFree(a);if(b)cudaFree(b);if(weights)cudaFree(weights);}
  void prepare(cudaStream_t stream,size_t n,size_t w) {
    if(!h){mlip_a1_check(cublasCreate(&h));mlip_a1_check(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
      mlip_a1_check(cublasSetPointerMode(h,CUBLAS_POINTER_MODE_HOST));
      std::fprintf(stderr,"MLIP_H2_GEMM enabled FP32-pedantic\n");}
    mlip_a1_check(cublasSetStream(h,stream));
    if(n>node_capacity || w>weight_capacity) {
      cudaStreamCaptureStatus status;mlip_h2_cuda(cudaStreamIsCapturing(stream,&status));
      if(status!=cudaStreamCaptureStatusNone)throw std::runtime_error("MLIP H2 needs warmup before capture");
    }
    if(n>node_capacity){if(a)mlip_h2_cuda(cudaFree(a));if(b)mlip_h2_cuda(cudaFree(b));
      mlip_h2_cuda(cudaMalloc((void**)&a,n*sizeof(float)));mlip_h2_cuda(cudaMalloc((void**)&b,n*sizeof(float)));node_capacity=n;}
    if(w>weight_capacity){if(weights)mlip_h2_cuda(cudaFree(weights));
      mlip_h2_cuda(cudaMalloc((void**)&weights,w*sizeof(float)));weight_capacity=w;}
  }
};
template<class X,class Z,class Y,class S,class M>
void mlip_h2_map(const Kokkos::DefaultExecutionSpace& space,int nodes,
                 const std::vector<int>& types,X x,Z z,Y y,S skip,M mix,bool reverse) {
  if(!nodes)return;
  if(types.size()!=size_t(nodes) || x.stride(2)!=1 || z.stride(1)!=1 || y.stride(1)!=1 ||
     x.extent(2)!=128 || z.extent(1)!=128 || y.extent(1)!=128 || skip.extent(1)!=16384 || mix.extent(0)!=16384)
    throw std::invalid_argument("MLIP H2 layout mismatch");
  const int count=skip.extent_int(0);
  for(int i=0;i<nodes;++i)if(types[i]<0 || types[i]>=count)
    throw std::invalid_argument("MLIP H2 requires valid prepared node types");
  static thread_local MlipH2Context ctx;
  ctx.prepare(space.cuda_stream(),size_t(nodes)*128,size_t(count+1)*16384);
  auto* packed=ctx.weights;auto* a=ctx.a;auto* b=ctx.b;
  Kokkos::parallel_for("MLIP H2 exact weight casts",Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(space,0,(count+1)*16384),
    KOKKOS_LAMBDA(const int i){packed[i]=i<count*16384 ? float(skip(i/16384,i%16384)) : float(mix(i-count*16384));});
  const float one=1.f,zero=0.f;
  if(reverse) {
    Kokkos::parallel_for("MLIP H2 adjoint cast",Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(space,0,nodes*128),
      KOKKOS_LAMBDA(const int i){a[i]=float(y(i/128,i%128));});
    mlip_a1_check(cublasSgemm(ctx.h,CUBLAS_OP_N,CUBLAS_OP_N,128,nodes,128,&one,
      packed+count*16384,128,a,128,&zero,z.data(),int(z.stride(0))));
  } else {
    mlip_a1_check(cublasSgemm(ctx.h,CUBLAS_OP_N,CUBLAS_OP_N,128,nodes,128,&one,
      packed+count*16384,128,z.data(),int(z.stride(0)),&zero,a,128));
  }
  for(int start=0;start<nodes;) {
    const int type=types[start];int end=start+1;while(end<nodes && types[end]==type)++end;
    mlip_a1_check(cublasSgemm(ctx.h,CUBLAS_OP_N,CUBLAS_OP_N,128,end-start,128,&one,
      packed+type*16384,128,reverse?a+start*128:x.data()+size_t(start)*x.stride(0),
      reverse?128:int(x.stride(0)),reverse?&zero:&one,reverse?b+start*128:a+start*128,128));
    start=end;
  }
  Kokkos::parallel_for("MLIP H2 result",Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(space,0,nodes*128),
    KOKKOS_LAMBDA(const int i){if(reverse)x(i/128,0,i%128)+=b[i];else y(i/128,i%128)=double(a[i]);});
}
struct MlipH2DoubleContext {
  cublasHandle_t h=nullptr;double *a=nullptr,*b=nullptr,*weights=nullptr;
  size_t node_capacity=0,weight_capacity=0;
  ~MlipH2DoubleContext(){if(h)cublasDestroy(h);if(a)cudaFree(a);if(b)cudaFree(b);if(weights)cudaFree(weights);}
  void prepare(cudaStream_t stream,size_t n,size_t w) {
    if(!h){mlip_a1_check(cublasCreate(&h));mlip_a1_check(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
      mlip_a1_check(cublasSetPointerMode(h,CUBLAS_POINTER_MODE_HOST));
      std::fprintf(stderr,"MLIP_H2_AFFINE_REVERSE enabled FP64-preserved\n");}
    mlip_a1_check(cublasSetStream(h,stream));
    if(n>node_capacity || w>weight_capacity) {
      cudaStreamCaptureStatus status;mlip_h2_cuda(cudaStreamIsCapturing(stream,&status));
      if(status!=cudaStreamCaptureStatusNone)throw std::runtime_error("MLIP H2 reverse needs warmup before capture");
    }
    if(n>node_capacity){if(a)mlip_h2_cuda(cudaFree(a));if(b)mlip_h2_cuda(cudaFree(b));
      mlip_h2_cuda(cudaMalloc((void**)&a,n*sizeof(double)));mlip_h2_cuda(cudaMalloc((void**)&b,n*sizeof(double)));node_capacity=n;}
    if(w>weight_capacity){if(weights)mlip_h2_cuda(cudaFree(weights));
      mlip_h2_cuda(cudaMalloc((void**)&weights,w*sizeof(double)));weight_capacity=w;}
  }
};
template<class X,class Z,class Y,class S,class M,class B,class W>
void mlip_h2_affine_reverse(const Kokkos::DefaultExecutionSpace& space,int nodes,
    const std::vector<int>& types,X direct,Z m1,Y adj,S skip,M mix,B readout,W node_weights) {
  if(!nodes)return;
  const int count=skip.extent_int(0);
  if(types.size()!=size_t(nodes) || direct.stride(1)!=1 || m1.stride(1)!=1 || adj.stride(1)!=1 ||
     direct.extent(1)!=128 || m1.extent(1)!=128 || adj.extent(1)!=128 || skip.extent(1)!=16384 || mix.extent(0)!=16384)
    throw std::invalid_argument("MLIP H2 affine reverse layout mismatch");
  for(int i=0;i<nodes;++i)if(types[i]<0 || types[i]>=count)
    throw std::invalid_argument("MLIP H2 affine requires valid prepared node types");
  static thread_local MlipH2DoubleContext ctx;
  ctx.prepare(space.cuda_stream(),size_t(nodes)*128,size_t(count+1)*16384);
  auto* packed=ctx.weights;auto* a=ctx.a;auto* b=ctx.b;
  Kokkos::parallel_for("MLIP H2 FP64 weight casts",Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(space,0,(count+1)*16384),
    KOKKOS_LAMBDA(const int i){packed[i]=i<count*16384 ? double(skip(i/16384,i%16384)) : double(mix(i-count*16384));});
  const double one=1.0,zero=0.0;
  mlip_a1_check(cublasDgemm(ctx.h,CUBLAS_OP_N,CUBLAS_OP_N,128,nodes,128,&one,
    packed+count*16384,128,adj.data(),int(adj.stride(0)),&zero,b,128));
  for(int start=0;start<nodes;) {
    const int type=types[start];int end=start+1;while(end<nodes && types[end]==type)++end;
    mlip_a1_check(cublasDgemm(ctx.h,CUBLAS_OP_N,CUBLAS_OP_N,128,end-start,128,&one,
      packed+type*16384,128,adj.data()+size_t(start)*adj.stride(0),int(adj.stride(0)),&zero,a+start*128,128));
    start=end;
  }
  Kokkos::parallel_for("MLIP H2 affine reverse result",Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(space,0,nodes*128),
    KOKKOS_LAMBDA(const int i){const int node=i/128,k=i%128;
      direct(node,k)+=a[i]+double(readout(k))*(node_weights.extent(0)!=0 ? node_weights(node) : 1.0);
      m1(node,k)=float(b[i]);});
}
}
#endif
'''

def source(code):
    code=once(code,'using Kokkos::ALL;',HEADER+'\nusing Kokkos::ALL;')
    for signature,args in [
        ('void MACEKokkos<Precision>::compute_H2(', 'H1,M1,H2,H2_weights_for_H1,H2_weights_for_M1,false'),
        ('void MACEKokkos<Precision>::reverse_H2(', 'H1_adj,M1_adj,H2_adj,H2_weights_for_H1_reverse,H2_weights_for_M1_reverse,true')]:
        left=code.index(signature);right=code.index('\ntemplate <typename Precision>',left+20)
        b=code[left:right]
        insertion='''#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr(std::is_same_v<Precision,float>) {
        if(mlip_h2_enabled()) {
            if(num_channels!=128 || !use_factorized_async_inference())
                throw std::invalid_argument("MLIP H2 requires FP32 Medium async execution");
            H2_CALL
            device_h2_stage_launches+=1;
            complete_device_stage("MLIP H2 GEMM");
            return;
        }
    }
#endif
'''
        if 'compute_H2' in signature:
            call='''if(h1_affine_v4()) {
                if(h1_affine_M0_scalar.extent(0)<size_t(num_nodes))throw std::logic_error("MLIP H2 missing affine scalar");
                mlip_h2_map(execution_space,num_nodes,execution_prepared_node_types_host,
                    h1_affine_M0_scalar,M1,H2,H2_weights_for_M0,H2_weights_for_M1,false);
            } else mlip_h2_map(execution_space,num_nodes,execution_prepared_node_types_host,'''+args+''');'''
        else:
            call='''if(h1_affine_v4()) {
                ensure_h1_affine_capacity(num_nodes);h1_affine_direct_rows=num_nodes;
                mlip_h2_affine_reverse(execution_space,num_nodes,execution_prepared_node_types_host,
                    h1_affine_M0_direct_adj,M1_adj,H2_adj,H2_weights_for_M0_reverse,H2_weights_for_M1_reverse,
                    readout_1_weights_for_M0,alchemical_node_weights);
            } else mlip_h2_map(execution_space,num_nodes,execution_prepared_node_types_host,'''+args+''');'''
        insertion=insertion.replace('H2_CALL',call)
        b=once(b,'    if (h1_affine_v4()) {',insertion+'    if (h1_affine_v4()) {')
        code=code[:left]+b+code[right:]
    return code
