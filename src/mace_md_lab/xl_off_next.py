"""Selected OFF23 follow-up R1 transformations on locked FP32 coefficients."""

from .xl_unified import replace_once

OFF_NEXT_RECIPE = dict(half_edges=True, angular_channels=False, forward_threads=256)

def selected_r1(source):
    recipe=OFF_NEXT_RECIPE
    if recipe['angular_channels']:source=accumulate_angular_channels(source)
    if recipe['half_edges']:source=cached_half_edges(source)
    if recipe['forward_threads']!=256:
        from .xl_r1_grid import forward_bounds
        width=recipe['forward_threads'];source=forward_bounds(source,width,512//width)
    return source

def cached_half_edges(source):
    left=source.index('void symmetrix_factorized_reverse_fused_v2(')
    right=source.index('extern "C" __global__',left)
    b=source[left:right]
    start=b.index('        if(threadIdx.x<2) {')
    end=b.index('        for(int i=threadIdx.x;i<40*128;',start)
    b=b[:start]+'''        if(threadIdx.x<2)
            bounds[threadIdx.x]=source_args.source_offsets[receiver+threadIdx.x];
'''+b[end:]
    b=replace_once(b,'        for(int edge=bounds[0]+warp;edge<bounds[1];edge+=warps) {',
        '''        for(int slot=bounds[0]+warp;slot<bounds[1];slot+=warps) {
            const int edge=source_args.source_edges[slot];''')
    b=replace_once(b,'if(neighbor<=receiver || !edge_is_active(edge_args.cutoff,radius))continue;',
                  'if(!edge_is_active(edge_args.cutoff,radius))continue;')
    return 'extern "C" __device__ __constant__ unsigned int mlip_xl_r1_half_edges_v1 = 1;\n'+source[:left]+b+source[right:]

def accumulate_angular_channels(source):
    """Contract Cartesian angular derivatives after summing a lane's channels."""
    left=source.index('void symmetrix_factorized_reverse_fused_v2(')
    right=source.index('extern "C" __global__',left)
    b=source[left:right]
    b=replace_once(b,'''            Scalar fx=0,fy=0,fz=0;
            for(int channel=lane;channel<128;channel+=32) {
                Scalar radial_force=0;
                Scalar angular[16]={};''','''            Scalar fx=0,fy=0,fz=0;
            Scalar radial_force=0;
            Scalar angular[16]={};
            for(int channel=lane;channel<128;channel+=32) {''')
    start=b.index('                fx+=radial_force*xr;')
    end=b.index('            for(int offset=16;',start)
    b=b[:start]+'''            }
            fx=radial_force*xr;fy=radial_force*yr;fz=radial_force*zr;
            #pragma unroll
            for(int lm=1;lm<16;++lm) {
                fx+=angular[lm]*edge_gradients[lm];
                fy+=angular[lm]*edge_gradients[16+lm];
                fz+=angular[lm]*edge_gradients[32+lm];
            }
'''+b[end:]
    return source[:left]+b+source[right:]
