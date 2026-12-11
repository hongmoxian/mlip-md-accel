"""Fixed-grid R1 scheduling and radial-read experiments for Medium FP32.

These transformations preserve runtime spline dimensions and coefficients.
They require the checked receiver-owned source from xl_unified; no variant
becomes a default without same-coordinate and complete-step measurements.
"""
import re
from .xl_unified import replace_once

def radial_cache(source, policy):
    if policy not in ('cg','cs','ca'):
        raise ValueError(policy)
    # Only the two overloads of evaluate_radial, not unrelated feature loads.
    left=source.index('inline Scalar evaluate_radial(')
    right=source.index('inline std::int32_t pair_type(',left)
    body=source[left:right]
    pattern=r'static_cast<const Scalar\*>\(radial.coefficients\)\[(radial_index\([^;]+?\))\]'
    body,n=re.subn(pattern,lambda m:f'__ld{policy}(static_cast<const Scalar*>(radial.coefficients) + {m[1]})',body)
    if n!=8:
        raise ValueError(f'Expected eight coefficient reads, found {n}')
    return source[:left]+body+source[right:]

def reverse_team(source, width):
    """Use 32, 64, or 128 threads per edge, retaining 256 threads per block.

    Each warp reduces its distinct channel slice. For width > 32 the warp
    leaders atomically add those contributions to the existing double forces.
    No edge or channel is omitted; neighbor counts need not be divisible.
    """
    if width not in (32,64,128):raise ValueError(width)
    if width==32:return source
    left=source.index('void symmetrix_factorized_reverse_fused_v2(')
    right=source.index('extern "C" __global__',left)
    body=source[left:right]
    body=replace_once(body,'const int warp = threadIdx.x / 32;',f'const int warp = threadIdx.x / 32;\n    const int edge_team=threadIdx.x/{width};\n    const int edge_lane=threadIdx.x%{width};')
    body=replace_once(body,'for(int edge=bounds[0]+warp;edge<bounds[1];edge+=warps)',f'for(int edge=bounds[0]+edge_team;edge<bounds[1];edge+={256//width})')
    body=replace_once(body,'for (int channel = lane; channel < 128; channel += 32)',f'for (int channel = edge_lane; channel < 128; channel += {width})')
    for component,offset in zip('xyz',('', '+1','+2')):
        body=replace_once(body,f'edge_args.directed_forces[coordinate_offset{offset}] -= double(local_force_{component});',f'atomicAdd(edge_args.directed_forces+coordinate_offset{offset}, -double(local_force_{component}));')
    return source[:left]+body+source[right:]

def reverse_warps(source, warps):
    if warps not in (4,8):raise ValueError(warps)
    if warps==8:return source
    left=source.index('extern "C" __global__ __launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2(')
    right=source.index('extern "C" __global__',left+12)
    body=source[left:right].replace('__launch_bounds__(256)','__launch_bounds__(128)').replace('constexpr int warps = 8,','constexpr int warps = 4,')
    source=source[:left]+body+source[right:]
    return replace_once(source,'symmetrix_factorized_reverse_threads_per_block =\n    256;', 'symmetrix_factorized_reverse_threads_per_block =\n    128;')

def forward_bounds(source, threads=128, minblocks=4):
    source=replace_once(source,'extern "C" __global__ void symmetrix_factorized_forward_v2(',f'extern "C" __global__ __launch_bounds__({threads},{minblocks}) void symmetrix_factorized_forward_v2(')
    return replace_once(source,'symmetrix_factorized_forward_threads_per_block =\n    256;',f'symmetrix_factorized_forward_threads_per_block =\n    {threads};')

def variants(source):
    return {
        'r1-grid-cg':radial_cache(source,'cg'),
        'r1-grid-cs':radial_cache(source,'cs'),
        'r1-grid-ca':radial_cache(source,'ca'),
        'r1-grid-edge64':reverse_team(source,64),
        'r1-grid-edge128':reverse_team(source,128),
        'r1-grid-warp4':reverse_warps(source,4),
        'r1-grid-f128':forward_bounds(source,128,4),
    }

def reverse_bounds(source,minblocks):
    return replace_once(source,'extern "C" __global__ __launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2(',f'extern "C" __global__ __launch_bounds__(256,{minblocks})\nvoid symmetrix_factorized_reverse_fused_v2(')

def packed_adjoints(source):
    """Evaluate identical linear adjoint combinations once per receiver."""
    import struct
    left=source.index('void symmetrix_factorized_reverse_fused_v2(')
    right=source.index('extern "C" __global__',left)
    body=source[left:right];keys=[];expressions=[]
    def pack(m):
        terms=re.findall(r'Scalar\(([^)]+)\) \* output_adjoint_\d+_(\d+)',m[2])
        if not terms:raise ValueError('Unexpected adjoint expression')
        key=tuple((struct.pack('f',float(c)),int(i)) for c,i in terms)
        if key not in keys:
            keys.append(key);expressions.append(' + '.join(f'Scalar({c})*src[{i}*128+ch]' for c,i in terms))
        return f'const Scalar row_adjoint_{m[1]} = packed[{keys.index(key)}*128+channel];'
    body,n=re.subn(r'const Scalar row_adjoint_(\d+)\s*=\s*([^;]+);',pack,body)
    if n!=76:raise ValueError(f'Unexpected contraction count {n}')
    body,n=re.subn(r'const Scalar output_adjoint_\d+_\d+\s*=\s*recv_grad\[\d+ \* 128 \+ channel\];','',body)
    if n!=40:raise ValueError(f'Unexpected receiver loads {n}')
    body=replace_once(body,'__shared__ Scalar recv_grad[40*128];',f'__shared__ Scalar packed[{len(keys)}*128];')
    start=body.index('        for(int i=threadIdx.x;i<40*128;');end=body.index('        __syncthreads();',start)
    assignments=[f'            packed[{i}*128+ch]={v};' for i,v in enumerate(expressions)];half=len(assignments)//2
    body=body[:start]+'''        const auto* src=static_cast<const Scalar*>(edge_args.output_adjoint)+receiver*5120LL;
        const int ch=threadIdx.x%128;
        if (threadIdx.x<128) {
'''+ '\n'.join(assignments[:half])+'\n        } else {\n'+'\n'.join(assignments[half:])+'\n        }\n'+body[end:]
    if 'recv_grad[' in body:raise ValueError('Unconverted receiver read')
    return source[:left]+body+source[right:]

def forward_split(source,channels=64):
    """Split each receiver's incident edges across teams, then reduce on-chip."""
    if channels not in (32,64,128):raise ValueError(channels)
    teams=256//channels;tiles=128//channels;size=40*channels
    start=source.index('inline void r1_forward_owner(');end=source.index('inline void r1_tiled_forward_owner(',start)
    body=source[start:end]
    body=replace_once(body,'Scalar* output)','Scalar* output, int edge_part, int edge_parts)')
    body=replace_once(body,'for (std::int32_t edge = edge_begin; edge < edge_end; ++edge)', 'for (std::int32_t edge = edge_begin+edge_part; edge < edge_end; edge+=edge_parts)')
    body,n=re.subn(r'output\[(\d+) \* \(128\) \+ \(channel\)\]',rf'output[\1 * {channels} + (channel%{channels})]',body)
    if n!=40:raise ValueError(f'Unexpected forward outputs {n}')
    source=source[:start]+body+source[end:]
    start=source.index('extern "C" __global__ void symmetrix_factorized_forward_v2(');end=source.index('extern "C" __global__',start+12)
    kernel=f'''extern "C" __global__ __launch_bounds__(256)
void symmetrix_factorized_forward_v2(SymmetrixJitCudaR1ForwardArgsV2 args)
{{
    __shared__ Scalar partial[{teams}][{size}];
    const int part=threadIdx.x/{channels}, lane=threadIdx.x%{channels};
    for (long long task=blockIdx.x;task<args.num_nodes*{tiles};task+=gridDim.x) {{
        const int receiver=task/{tiles}, tile=task%{tiles};
        r1_forward_owner(&args,receiver,tile*{channels}+lane,partial[part],part,{teams});
        __syncthreads();
        for(int i=threadIdx.x;i<{size};i+=blockDim.x) {{
            Scalar value=partial[0][i];
            #pragma unroll
            for(int p=1;p<{teams};++p)value+=partial[p][i];
            static_cast<Scalar*>(args.output)[receiver*5120LL+(i/{channels})*128+tile*{channels}+i%{channels}]=value;
        }}
        __syncthreads();
    }}
}}

'''
    return source[:start]+kernel+source[end:]

def second_variants(source):
    return {
        'r1-grid-f256b3':forward_bounds(source,256,3),
        'r1-grid-f256b4':forward_bounds(source,256,4),
        'r1-grid-b256b4':reverse_bounds(source,4),
        'r1-grid-packed':packed_adjoints(source),
        'r1-grid-split128':forward_split(source,128),
        'r1-grid-split64':forward_split(source,64),
        'r1-grid-split32':forward_split(source,32),
    }

def radial_aos4(source):
    """Load four unchanged FP32 polynomial coefficients with one vector load.

    Requires the native mlip_xl_r1_aos4_v1 one-time table permutation.
    """
    if 'using Scalar = float;' not in source:raise ValueError('AOS4 requires FP32')
    source=replace_once(source,'''return (((static_cast<std::size_t>(radial.edge_types == 1 ? 0 : edge_type) * radial.intervals + interval)
        * 4u + coefficient) * radial.functions + function);''','''return (((static_cast<std::size_t>(radial.edge_types == 1 ? 0 : edge_type) * radial.intervals + interval)
        * radial.functions + function) * 4u + coefficient);''')
    old='\n'.join(f'    const Scalar c{i} = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, {i}, function)];' for i in range(4))
    if source.count(old)!=2:raise ValueError('Unexpected coefficient groups')
    new='''    const float4 coeff = __ldg(reinterpret_cast<const float4*>(
        static_cast<const Scalar*>(radial.coefficients)+radial_index(radial,edge_type,point.interval,0,function)));
    const Scalar c0=coeff.x, c1=coeff.y, c2=coeff.z, c3=coeff.w;'''
    source=source.replace(old,new)
    return 'extern "C" __device__ __constant__ unsigned int mlip_xl_r1_aos4_v1 = 1;\n'+source

def forward_pair_groups(source):
    """Process all edges in species-pair groups to bound the table working set."""
    left=source.index('inline void r1_forward_owner(')
    right=source.index('inline void r1_tiled_forward_owner(',left)
    body=source[left:right]
    body=replace_once(body,'    Scalar* output)','    Scalar* output, int group)')
    body,n=re.subn(r'Scalar value_(\d+) = Scalar\(0\);',lambda m:f'Scalar value_{m[1]} = group==0 ? Scalar(0) : output[{m[1]}*128+channel];',body)
    if n!=40:raise ValueError('Expected Medium rows')
    body=replace_once(body,'        const EvaluationPoint point = evaluation_point(','''        if(edge_type!=group)continue;
        const EvaluationPoint point = evaluation_point(''')
    source=source[:left]+body+source[right:]
    left=source.index('extern "C" __global__ void symmetrix_factorized_forward_v2(')
    right=source.index('extern "C" __global__',left+12)
    kernel='''extern "C" __global__ void symmetrix_factorized_forward_v2(SymmetrixJitCudaR1ForwardArgsV2 args)
{
    const long long owners=args.num_nodes*128,stride=static_cast<long long>(blockDim.x)*gridDim.x;
    for(int group=0;group<args.active_type_count*(args.active_type_count+1)/2;++group) {
        for(long long owner=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;owner<owners;owner+=stride)
            r1_forward_owner(&args,owner/128,owner%128,static_cast<Scalar*>(args.output)+(owner/128)*5120,group);
    }
}

'''
    return source[:left]+kernel+source[right:]

def forward_path_groups(source,paths_per_group=2):
    """Stream independent TP output paths in groups, preserving edge sums.

    Disjoint output rows need no atomics or inter-block synchronization. Small
    groups reduce the live accumulator set and the concurrently accessed table
    working set without changing spline sampling or truncating contractions.
    """
    if paths_per_group not in (1,2,5):raise ValueError(paths_per_group)
    left=source.index('__device__ __attribute__((always_inline)) inline void r1_forward_owner(')
    right=source.index('__device__ __attribute__((always_inline)) inline void r1_tiled_forward_owner(',left)
    body=source[left:right]
    matches=list(re.finditer(r'        const Scalar radial_(\d+) = evaluate_radial\(',body))
    if [int(m[1]) for m in matches]!=list(range(10)):raise ValueError('Expected ten Medium radial paths')
    finish=body.index('\n    }\n    output[')
    chunks=[body[m.start():matches[i+1].start() if i+1<len(matches) else finish] for i,m in enumerate(matches)]
    prefix=body[:matches[0].start()]
    all_rows=[];helpers=[]
    for group,first in enumerate(range(0,10,paths_per_group)):
        selected=''.join(chunks[first:first+paths_per_group])
        rows=sorted(set(map(int,re.findall(r'value_(\d+) \+=',selected))))
        all_rows.extend(rows)
        head=prefix.replace('r1_forward_owner(',f'r1_forward_paths_{group}(')
        head=re.sub(r'    Scalar value_(\d+) = Scalar\(0\);\n',lambda m:m[0] if int(m[1]) in rows else '',head)
        stores=''.join(f'    output[{row} * (128) + (channel)] = value_{row};\n' for row in rows)
        helpers.append(head+selected+'\n    }\n'+stores+'}\n\n')
    if sorted(all_rows)!=list(range(40)):raise ValueError('TP path groups must partition the output rows')
    source=source[:left]+''.join(helpers)+source[right:]
    left=source.index('extern "C" __global__ void symmetrix_factorized_forward_v2(')
    right=source.index('extern "C" __global__',left+12)
    calls='\n'.join(f'            case {i}: r1_forward_paths_{i}(&args,receiver,channel,output);break;' for i in range(len(helpers)))
    kernel=f'''extern "C" __global__ void symmetrix_factorized_forward_v2(SymmetrixJitCudaR1ForwardArgsV2 args)
{{
    const long long owners=args.num_nodes*128;
    const long long stride=static_cast<long long>(blockDim.x)*gridDim.x;
    for(int group=0;group<{len(helpers)};++group) {{
        for(long long owner=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;owner<owners;owner+=stride) {{
            const int receiver=owner/128,channel=owner%128;
            auto* output=static_cast<Scalar*>(args.output)+receiver*5120LL;
            switch(group) {{
{calls}
            }}
        }}
    }}
}}

'''
    return source[:left]+kernel+source[right:]

def reverse_cached_channels(source):
    """Keep one channel's receiver adjoints in registers across all its edges."""
    left=source.index('extern "C" __global__ __launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2(')
    right=source.index('extern "C" __global__',left+12)
    b=source[left:right]
    b=replace_once(b,'__launch_bounds__(256)','__launch_bounds__(128,4)')
    b=replace_once(b,'constexpr int warps = 8,','constexpr int warps = 4,')
    b=replace_once(b,'__shared__ Scalar recv_grad[40*128];','Scalar recv_cached[40];\n    const int channel=threadIdx.x;')
    b=replace_once(b,'__shared__ Scalar gradients[warps][48];','__shared__ Scalar gradients[1][48];')
    b=replace_once(b,'''        for(int i=threadIdx.x;i<40*128;i+=blockDim.x)
            recv_grad[i]=static_cast<const Scalar*>(edge_args.output_adjoint)[receiver*5120LL+i];''','''        #pragma unroll
        for(int i=0;i<40;++i)
            recv_cached[i]=static_cast<const Scalar*>(edge_args.output_adjoint)[receiver*5120LL+i*128+channel];''')
    b=replace_once(b,'for(int edge=bounds[0]+warp;edge<bounds[1];edge+=warps)','for(int edge=bounds[0];edge<bounds[1];++edge)')
    b=b.replace('gradients[warp]','gradients[0]')
    b=replace_once(b,'                if (lane == 0) {','                if (threadIdx.x == 0) {')
    b=b.replace('__syncwarp();','__syncthreads();')
    b=replace_once(b,'for (int channel = lane; channel < 128; channel += 32) {','{')
    b,n=re.subn(r'recv_grad\[(\d+) \* 128 \+ channel\]',r'recv_cached[\1]',b)
    if n!=40:raise ValueError(f'Unexpected cached adjoints {n}')
    for component,offset in zip('xyz',('', '+1','+2')):
        b=replace_once(b,f'edge_args.directed_forces[coordinate_offset{offset}] -= double(local_force_{component});',f'atomicAdd(edge_args.directed_forces+coordinate_offset{offset}, -double(local_force_{component}));')
    source=source[:left]+b+source[right:]
    return replace_once(source,'symmetrix_factorized_reverse_threads_per_block =\n    256;','symmetrix_factorized_reverse_threads_per_block =\n    128;')

def reverse_path_groups(source,paths_per_group=2):
    """Stream fixed subsets of radial TP paths over the same receiver schedule."""
    if paths_per_group not in (2,5):raise ValueError(paths_per_group)
    start=source.index('void symmetrix_factorized_reverse_fused_v2(')
    end=source.index('extern "C" __global__',start)
    body=source[start:end]
    left=body.index('                Scalar local_src_0 = Scalar(0);')
    right=body.index('\n            }\n            for (int offset',left)
    contractions=body[left:right]
    blocks=[]
    for m in re.finditer(r'Scalar radial_value_(\d+) = Scalar\(0\);',contractions):
        a=contractions.rfind('{',0,m.start());depth=1;b=a+1
        while depth:
            depth+=(contractions[b]=='{')-(contractions[b]=='}');b+=1
        blocks.append((int(m[1]),a,b))
    if sorted(x[0] for x in blocks)!=list(range(10)):raise ValueError('Expected ten reverse radial paths')
    cases=[]
    for group,first in enumerate(range(0,10,paths_per_group)):
        selected=set(range(first,min(first+paths_per_group,10)));c=contractions
        for path,a,b in sorted(blocks,key=lambda x:x[1],reverse=True):
            if path not in selected:c=c[:a]+c[b:]
        used=set(map(int,re.findall(r'local_src_(\d+) \+=',c)))
        for i in range(4):
            if i not in used:
                c=c.replace(f'                Scalar local_src_{i} = Scalar(0);','')
                c=c.replace(f'                atomicAdd(source_adjoint + source*512LL + {i}*128 + channel, local_src_{i});','')
        cases.append(f'                case {group}: {{\n{c}\n                break; }}')
    body=body[:left]+'                switch(path_group) {\n'+'\n'.join(cases)+'\n                }'+body[right:]
    body=replace_once(body,'    for (int receiver=blockIdx.x;',f'    for (int path_group=0;path_group<{len(cases)};++path_group) {{\n    for (int receiver=blockIdx.x;')
    # Close the new path-group loop immediately before the kernel's closing brace.
    last=body.rfind('}')
    body=body[:last]+'    }\n'+body[last:]
    return source[:start]+body+source[end:]


def radial_path4(source):
    """Keep each 128-channel radial path contiguous across intervals and pairs."""
    source=radial_aos4(source)
    source=replace_once(source,"""return (((static_cast<std::size_t>(radial.edge_types == 1 ? 0 : edge_type) * radial.intervals + interval)
        * radial.functions + function) * 4u + coefficient);""","""return ((((static_cast<std::size_t>(function/128)*radial.edge_types + (radial.edge_types == 1 ? 0 : edge_type))
        * radial.intervals + interval)*128u + function%128)*4u + coefficient);""")
    return 'extern "C" __device__ __constant__ unsigned int mlip_xl_r1_path4_v1 = 1;\n'+source

def forward_prefetch(source,tile=2):
    """Evaluate a short tile of edge radial weights before its contractions."""
    if tile not in (2,4):raise ValueError(tile)
    left=source.index('inline void r1_forward_owner(');right=source.index('inline void r1_tiled_forward_owner(',left)
    b=source[left:right]
    first=b.index('    for (std::int32_t edge = edge_begin;')
    last=b.index('\n    }\n    output[')
    edgebody=b[b.index('{',first)+1:last]
    pat=r'const Scalar radial_(\d+) = evaluate_radial\(\s*args->radial, edge_type, point, (\d+) \+ channel\);'
    def repl(m):
        if int(m[2])!=int(m[1])*128:raise ValueError('Unexpected radial offset')
        return f'const Scalar radial_{m[1]} = weights[slot][{m[1]}];'
    edgebody,n=re.subn(pat,repl,edgebody)
    if n!=10:raise ValueError(f'Unexpected radial loads {n}')
    init='\n'.join(f'                weights[slot][{p}]=evaluate_radial(args->radial,edge_type,point,{p*128}+channel);' for p in range(10))
    loop=f'''    for (int base=edge_begin;base<edge_end;base+={tile}) {{
        Scalar weights[{tile}][10];
        #pragma unroll
        for(int slot=0;slot<{tile};++slot) {{
            const int edge=base+slot;
            if(edge<edge_end && edge_is_active(args->cutoff,args->radius[edge])) {{
                const int source_type=args->type_to_active[args->neigh_types[edge]];
                const int edge_type=pair_type(receiver_type,source_type,args->active_type_count);
                const auto point=evaluation_point(args->radial,args->radius[edge]);
{init}
            }}
        }}
        #pragma unroll
        for(int slot=0;slot<{tile};++slot) {{
            const int edge=base+slot;
            if(edge>=edge_end)continue;
{edgebody}
        }}
    }}'''
    b=b[:first]+loop+b[last+len('\n    }'):]
    return source[:left]+b+source[right:]
