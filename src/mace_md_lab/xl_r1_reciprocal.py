"""Experimental reciprocal-edge R1 reverse for local periodic Medium graphs.

Requires a symmetric directed graph, local feature indices, and at most one
periodic image per atom pair (cutoff below half the shortest orthogonal box).
Forward and interpolation are unchanged. A pair's two energy derivatives are
combined using Y_lm(-r) = (-1)^l Y_lm(r). Source gradients are accumulated for
both endpoints. This is not admitted for distributed or asymmetric graphs.
"""
import math,re
from .xl_unified import replace_once

def forward_terms(source):
    b=source[source.index('inline void r1_forward_owner('):source.index('inline void r1_tiled_forward_owner(')]
    pattern=(r'const Scalar product_(\d+) = radial_(\d+)\s*'
             r'\* static_cast<const Scalar\*>\(args->harmonics_values\)\[edge_offset \+ (\d+)\]\s*'
             r'\* static_cast<const Scalar\*>\(args->neighbor_features\)\[\(source_offset \+ (\d+)\) \* 128 \+ channel\];')
    products={int(i):dict(path=int(p),lm=int(lm),feature=int(f),rows=[]) for i,p,lm,f in re.findall(pattern,b)}
    for row,c,i in re.findall(r'value_(\d+) \+= Scalar\(([^)]+)\) \* product_(\d+);',b):
        products[int(i)]['rows'].append((int(row),c))
    if len(products)!=76 or any(not t['rows'] for t in products.values()):raise ValueError('Unexpected Medium TP program')
    return products

def source(base,cache='cg',angular_per_path=False,factor_forces=False):
    terms=forward_terms(base)
    contractions=[]
    for path in range(10):
        ts=[(i,t) for i,t in terms.items() if t['path']==path]
        ls={math.isqrt(t['lm']) for _,t in ts}
        if len(ls)!=1:raise ValueError('Each radial path must have one harmonic order')
        sign=-1 if next(iter(ls))%2 else 1
        contractions += ['                {',f'                Scalar w,dw; evaluate_radial(edge_args.radial,edge_type,point,{128*path}+channel,w,dw);']
        order=next(iter(ls));first_lm=order*order
        if angular_per_path:
            contractions += [f'                Scalar path_angular[{2*order+1}]={{}};']
        if factor_forces:
            contractions += ['                Scalar path_radial=0;']
            for lm in sorted({t['lm'] for _,t in ts}):
                contractions += [f'''                {{
                    const Scalar y=harmonics_values[edge_offset+{lm}];
                    const Scalar wy=w*y;
                    Scalar weighted=0;''']
                for i,t in ts:
                    if t['lm']!=lm:continue
                    gi=' + '.join(f'Scalar({c})*recv_grad[{row}*128+channel]' for row,c in t['rows'])
                    gj=' + '.join(f'Scalar({c})*'+(f'__ldcg(neighbor_grad+{row}*128+channel)' if cache=='cg' else f'neighbor_grad[{row}*128+channel]') for row,c in t['rows'])
                    f=t['feature']
                    contractions += [f'''                    {{
                        const Scalar gi={gi},gj={gj};
                        neighbor_src_{f} += wy*gi;
                        receiver_src_{f} += Scalar({sign})*wy*gj;
                        weighted += neighbor_features[{f}*128+channel]*gi
                            + Scalar({sign})*receiver_features[{f}*128+channel]*gj;
                    }}''']
                contractions += [f'''                    path_radial += weighted*y;
                    {f'path_angular[{lm-first_lm}]' if angular_per_path else f'angular[{lm}]'} += w*weighted;
                }}''']
            contractions += ['                radial_force += dw*path_radial;']
        for i,t in ([] if factor_forces else ts):
            gi=' + '.join(f'Scalar({c})*recv_grad[{row}*128+channel]' for row,c in t['rows'])
            gj=' + '.join(f'Scalar({c})*'+(f'__ldcg(neighbor_grad+{row}*128+channel)' if cache=='cg' else f'neighbor_grad[{row}*128+channel]') for row,c in t['rows'])
            h,f=t['lm'],t['feature']
            contractions += [f'''                {{
                    const Scalar gi={gi};
                    const Scalar gj={gj};
                    const Scalar y=harmonics_values[edge_offset+{h}];
                    neighbor_src_{f} += w*y*gi;
                    receiver_src_{f} += Scalar({sign})*w*y*gj;
                    const Scalar weighted=neighbor_features[{f}*128+channel]*gi
                        + Scalar({sign})*receiver_features[{f}*128+channel]*gj;
                    radial_force += dw*weighted*y;
                    {f'path_angular[{h-first_lm}]' if angular_per_path else f'angular[{h}]'} += w*weighted;
                }}''']
        if angular_per_path and order:
            contractions += [f'''                #pragma unroll
                for(int m=0;m<{2*order+1};++m) {{
                    fx+=path_angular[m]*edge_gradients[{first_lm}+m];
                    fy+=path_angular[m]*edge_gradients[{16+first_lm}+m];
                    fz+=path_angular[m]*edge_gradients[{32+first_lm}+m];
                }}''']
        contractions+=['                }']
    stores='\n'.join(f'''                atomicAdd(source_adjoint+neighbor*512LL+{f}*128+channel,neighbor_src_{f});
                partial[warp][{f}*128+channel]=receiver_src_{f};''' for f in range(4))
    declarations='\n'.join(f'''                Scalar neighbor_src_{f}=Scalar(0);
                Scalar receiver_src_{f}=partial[warp][{f}*128+channel];''' for f in range(4))
    kernel='''extern "C" __global__ __launch_bounds__(256)
void symmetrix_factorized_reverse_fused_v2(
    SymmetrixJitCudaR1SourceArgsV2 source_args, SymmetrixJitCudaR1EdgeArgsV2 edge_args)
{
    constexpr int warps=8,features=512;
    __shared__ Scalar recv_grad[40*128];
    __shared__ Scalar partial[warps][features];
    __shared__ Scalar gradients[warps][48];
    __shared__ int bounds[2];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const auto* all_features=static_cast<const Scalar*>(edge_args.neighbor_features);
    const auto* all_grad=static_cast<const Scalar*>(edge_args.output_adjoint);
    const auto* harmonics_values=static_cast<const Scalar*>(edge_args.harmonics_values);
    const auto* stored_gradients=static_cast<const Scalar*>(edge_args.harmonics_gradients);
    auto* source_adjoint=static_cast<Scalar*>(source_args.source_adjoint);
    for(int receiver=blockIdx.x;receiver<edge_args.num_nodes;receiver+=gridDim.x) {
        if(threadIdx.x<2) {
            int lo=0,hi=edge_args.num_edges,target=receiver+threadIdx.x;
            while(lo<hi){int mid=lo+(hi-lo)/2;if(edge_args.edge_receivers[mid]<target)lo=mid+1;else hi=mid;}
            bounds[threadIdx.x]=lo;
        }
        for(int i=threadIdx.x;i<40*128;i+=blockDim.x)recv_grad[i]=all_grad[receiver*5120LL+i];
        for(int i=lane;i<features;i+=32)partial[warp][i]=Scalar(0);
        __syncthreads();
        const auto* receiver_features=all_features+receiver*512LL;
        const int receiver_type=edge_args.type_to_active[edge_args.node_types[receiver]];
        for(int edge=bounds[0]+warp;edge<bounds[1];edge+=warps) {
            const int neighbor=edge_args.neigh_indices[edge];
            const double radius=edge_args.radius[edge];
            if(neighbor<=receiver || !edge_is_active(edge_args.cutoff,radius))continue;
            const int neighbor_type=edge_args.type_to_active[edge_args.neigh_types[edge]];
            const int edge_type=pair_type(receiver_type,neighbor_type,edge_args.active_type_count);
            const auto point=evaluation_point(edge_args.radial,radius);
            const auto* neighbor_features=all_features+neighbor*512LL;
            const auto* neighbor_grad=all_grad+neighbor*5120LL;
            const std::size_t edge_offset=std::size_t(edge)*16,coordinate_offset=std::size_t(edge)*3;
            const bool float_xyz=edge_args.coordinate_scalar_size==sizeof(float);
            const auto* xyz64=static_cast<const double*>(edge_args.xyz);
            const auto* xyz32=static_cast<const float*>(edge_args.xyz);
            const double div=edge_args.coordinates_are_unit?1.0:radius;
            const Scalar xr=Scalar((float_xyz?double(xyz32[coordinate_offset]):xyz64[coordinate_offset])/div);
            const Scalar yr=Scalar((float_xyz?double(xyz32[coordinate_offset+1]):xyz64[coordinate_offset+1])/div);
            const Scalar zr=Scalar((float_xyz?double(xyz32[coordinate_offset+2]):xyz64[coordinate_offset+2])/div);
            const Scalar* edge_gradients=stored_gradients?stored_gradients+3*edge_offset:gradients[warp];
            if(!stored_gradients) {
                if(lane==0) {
                    if(!edge_args.coordinates_are_unit && float_xyz) {
                        double xyz[3]={xyz32[coordinate_offset],xyz32[coordinate_offset+1],xyz32[coordinate_offset+2]};
                        direct_harmonic_gradients(xyz,sizeof(double),0,0,radius,gradients[warp]);
                    } else direct_harmonic_gradients(edge_args.xyz,edge_args.coordinate_scalar_size,
                        edge_args.coordinates_are_unit,coordinate_offset,radius,gradients[warp]);
                }
                __syncwarp();
            }
            Scalar fx=0,fy=0,fz=0;
            for(int channel=lane;channel<128;channel+=32) {
                Scalar radial_force=0;
                Scalar angular[16]={};
@DECL@
@CONTRACTIONS@
@STORES@
                fx+=radial_force*xr;fy+=radial_force*yr;fz+=radial_force*zr;
                #pragma unroll
                for(int lm=1;lm<16;++lm) {
                    fx+=angular[lm]*edge_gradients[lm];
                    fy+=angular[lm]*edge_gradients[16+lm];
                    fz+=angular[lm]*edge_gradients[32+lm];
                }
            }
            for(int offset=16;offset>0;offset/=2) {
                fx+=__shfl_down_sync(0xffffffffu,fx,offset);
                fy+=__shfl_down_sync(0xffffffffu,fy,offset);
                fz+=__shfl_down_sync(0xffffffffu,fz,offset);
            }
            if(lane==0) {
                edge_args.directed_forces[coordinate_offset]-=double(fx);
                edge_args.directed_forces[coordinate_offset+1]-=double(fy);
                edge_args.directed_forces[coordinate_offset+2]-=double(fz);
            }
            __syncwarp();
        }
        __syncthreads();
        for(int i=threadIdx.x;i<features;i+=blockDim.x) {
            Scalar value=0;
            #pragma unroll
            for(int w=0;w<warps;++w)value+=partial[w][i];
            atomicAdd(source_adjoint+receiver*512LL+i,value);
        }
        __syncthreads();
    }
}
'''.replace('@DECL@',declarations).replace('@CONTRACTIONS@','\n'.join(contractions)).replace('@STORES@',stores)
    if angular_per_path:
        kernel=kernel.replace('                Scalar angular[16]={};\n','')
        kernel=replace_once(kernel,'''                #pragma unroll
                for(int lm=1;lm<16;++lm) {
                    fx+=angular[lm]*edge_gradients[lm];
                    fy+=angular[lm]*edge_gradients[16+lm];
                    fz+=angular[lm]*edge_gradients[32+lm];
                }
''','')
    left=base.index('extern "C" __global__ __launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2(')
    right=base.index('extern "C" __global__',left+12)
    return 'extern "C" __device__ __constant__ unsigned int mlip_xl_r1_reciprocal_v1 = 1;\n'+base[:left]+kernel+base[right:]

def tune_reverse(code,warps=8,min_blocks=1):
    """Change only reciprocal launch resources; retain all contractions."""
    if warps not in (4,8,16) or min_blocks not in (1,2,3,4):raise ValueError('unsupported launch')
    code=replace_once(code,'constexpr int warps=8,features=512;',f'constexpr int warps={warps},features=512;')
    code=replace_once(code,'__launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2(',f'__launch_bounds__({32*warps},{min_blocks})\nvoid symmetrix_factorized_reverse_fused_v2(')
    if warps!=8:
        code=replace_once(code,'symmetrix_factorized_reverse_threads_per_block =\n    256;',f'symmetrix_factorized_reverse_threads_per_block =\n    {32*warps};')
    return code

def channel_tiles(code,tile=32):
    """Partition channels across blocks, including a shared-adjoint tile.

    Blocks write disjoint source-feature channels. Their Cartesian force
    contributions require double atomics on the same directed edge.
    """
    if tile not in (32,64):raise ValueError(tile)
    left=code.index('void symmetrix_factorized_reverse_fused_v2(')
    right=code.index('extern "C" __global__',left)
    b=code[left:right]
    b=replace_once(b,'constexpr int warps=8,features=512;',f'constexpr int warps=8,features={tile*4};')
    b=replace_once(b,'__shared__ Scalar recv_grad[40*128];',f'__shared__ Scalar recv_grad[40*{tile}];')
    b=replace_once(b,'for(int receiver=blockIdx.x;receiver<edge_args.num_nodes;receiver+=gridDim.x) {',f'''for(int owner=blockIdx.x;owner<edge_args.num_nodes*{128//tile};owner+=gridDim.x) {{
        const int receiver=owner/{128//tile},channel_base=(owner%{128//tile})*{tile};''')
    b=replace_once(b,'for(int i=threadIdx.x;i<40*128;i+=blockDim.x)recv_grad[i]=all_grad[receiver*5120LL+i];',f'for(int i=threadIdx.x;i<40*{tile};i+=blockDim.x)recv_grad[i]=all_grad[receiver*5120LL+(i/{tile})*128+i%{tile}+channel_base];')
    b=replace_once(b,'for(int channel=lane;channel<128;channel+=32) {',f'for(int local_channel=lane;local_channel<{tile};local_channel+=32) {{\n                const int channel=channel_base+local_channel;')
    b=re.sub(r'recv_grad\[(\d+)\*128\+channel\]',lambda m:f'recv_grad[{m[1]}*{tile}+local_channel]',b)
    b=re.sub(r'partial\[warp\]\[(\d+)\*128\+channel\]',lambda m:f'partial[warp][{m[1]}*{tile}+local_channel]',b)
    b=replace_once(b,'atomicAdd(source_adjoint+receiver*512LL+i,value);',f'atomicAdd(source_adjoint+receiver*512LL+(i/{tile})*128+i%{tile}+channel_base,value);')
    for offset,component in zip(('','+1','+2'),'xyz'):
        b=replace_once(b,f'edge_args.directed_forces[coordinate_offset{offset}]-=double(f{component});',f'atomicAdd(edge_args.directed_forces+coordinate_offset{offset},-double(f{component}));')
    return code[:left]+b+code[right:]

def lower_gradients(code):
    """Cooperatively recover angular derivatives from the retained Y basis."""
    from .xl_harmonic_lowering import cuda_helper
    left=code.index('            if(!stored_gradients) {',code.index('void symmetrix_factorized_reverse_fused_v2('))
    right=code.index('            Scalar fx=0,fy=0,fz=0;',left)
    code=code[:left]+'''            if(!stored_gradients) {
                cooperative_gradients(harmonics_values+edge_offset,radius,lane,gradients[warp]);
                __syncwarp();
            }
'''+code[right:]
    left=code.index('extern "C" __global__ __launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2(')
    return code[:left]+cuda_helper()+'\n'+code[left:]

def pair_groups(code):
    """Stream one unordered species-pair table at a time, preserving all edges."""
    left=code.index('void symmetrix_factorized_reverse_fused_v2(')
    right=code.index('extern "C" __global__',left)
    b=code[left:right]
    b=replace_once(b,'    for(int receiver=blockIdx.x;receiver<edge_args.num_nodes;receiver+=gridDim.x) {','''    for(int group=0;group<edge_args.active_type_count*(edge_args.active_type_count+1)/2;++group) {
    for(int receiver=blockIdx.x;receiver<edge_args.num_nodes;receiver+=gridDim.x) {
        const int receiver_type=edge_args.type_to_active[edge_args.node_types[receiver]];
        bool relevant=false;
        for(int other=0;other<edge_args.active_type_count;++other)
            relevant |= pair_type(receiver_type,other,edge_args.active_type_count)==group;
        if(!relevant)continue;''')
    b=replace_once(b,'        const auto* receiver_features=all_features+receiver*512LL;\n        const int receiver_type=edge_args.type_to_active[edge_args.node_types[receiver]];','        const auto* receiver_features=all_features+receiver*512LL;')
    b=replace_once(b,'            const int edge_type=pair_type(receiver_type,neighbor_type,edge_args.active_type_count);','''            const int edge_type=pair_type(receiver_type,neighbor_type,edge_args.active_type_count);
            if(edge_type!=group)continue;''')
    b=b.rstrip()+'\n}\n'
    return code[:left]+b+code[right:]

def directed_source(base):
    """Same derivative program, one directed edge at a time; no symmetry needed."""
    s=source(base)
    s=s.replace('mlip_xl_r1_reciprocal_v1','mlip_xl_r1_vjp_v1')
    s=replace_once(s,'neighbor<=receiver || !edge_is_active','!edge_is_active')
    s=replace_once(s,'    __shared__ Scalar partial[warps][features];\n','')
    s=replace_once(s,'        for(int i=lane;i<features;i+=32)partial[warp][i]=Scalar(0);\n','')
    s,n=re.subn(r'                    const Scalar gj=[^;]+;\n','',s)
    if n!=76:raise ValueError(f'Unexpected paired adjoints {n}')
    s,n=re.subn(r'                    receiver_src_\d \+= Scalar\(-?1\)\*w\*y\*gj;\n','',s)
    if n!=76:raise ValueError(f'Unexpected paired source updates {n}')
    s,n=re.subn(r'\n                        \+ Scalar\(-?1\)\*receiver_features\[\d\*128\+channel\]\*gj;',';',s)
    if n!=76:raise ValueError(f'Unexpected paired weights {n}')
    for f in range(4):
        s=replace_once(s,f'                Scalar receiver_src_{f}=partial[warp][{f}*128+channel];\n','')
        s=replace_once(s,f'                partial[warp][{f}*128+channel]=receiver_src_{f};','')
    s=replace_once(s,'''        for(int i=threadIdx.x;i<features;i+=blockDim.x) {
            Scalar value=0;
            #pragma unroll
            for(int w=0;w<warps;++w)value+=partial[w][i];
            atomicAdd(source_adjoint+receiver*512LL+i,value);
        }
''','')
    return s
