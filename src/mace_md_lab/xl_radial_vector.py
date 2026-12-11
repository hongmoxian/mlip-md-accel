"""Exact four-coefficient FP32 vector readers for the R0 radial table."""
from .xl_unified import replace_once

def r0_aos4(source):
    if 'using Scalar = float;' not in source:raise ValueError('FP32 required')
    source=replace_once(source,'''    const std::size_t base =
        ((static_cast<std::size_t>(edge_type)*spline.intervals+coordinates.interval)*4)
        *spline.functions+function;
    const Scalar c0 = coefficients[base];
    const Scalar c1 = coefficients[base+spline.functions];
    const Scalar c2 = coefficients[base+2*spline.functions];
    const Scalar c3 = coefficients[base+3*spline.functions];''','''    const std::size_t base =
        ((static_cast<std::size_t>(edge_type)*spline.intervals+coordinates.interval)
        *spline.functions+function)*4;
    const float4 c=__ldg(reinterpret_cast<const float4*>(coefficients+base));
    const Scalar c0=c.x,c1=c.y,c2=c.z,c3=c.w;''')
    return 'extern "C" __device__ __constant__ unsigned int mlip_xl_r0_aos4_v1 = 1;\n'+source

def forward_width(source,width):
    if width not in (64,128):raise ValueError(width)
    for old,new in [
        ('constexpr int forward_threads_per_block = 32;',f'constexpr int forward_threads_per_block = {width};'),
        ('symmetrix_operator_r0_forward_threads_per_block_v1 = 32;',f'symmetrix_operator_r0_forward_threads_per_block_v1 = {width};'),
        ('symmetrix_operator_r0_forward_extent_multiplier_v1 = 4;',f'symmetrix_operator_r0_forward_extent_multiplier_v1 = {128//width};'),
        ('static_assert(forward_threads_per_block == 32 && r0_l_max == 3);',f'static_assert(forward_threads_per_block == {width} && r0_l_max == 3);'),
        ('constexpr int tiles = channel_count / 32;',f'constexpr int tiles = channel_count / {width};'),
        ('const int channel = (task % tiles)*32 + threadIdx.x;',f'const int channel = (task % tiles)*{width} + threadIdx.x;')]:
        source=replace_once(source,old,new)
    return source

def reverse_width(source,width=128):
    if width!=128:raise ValueError(width)
    source=replace_once(source,'constexpr int coordinate_reverse_threads_per_block = 256;','constexpr int coordinate_reverse_threads_per_block = 128;')
    return replace_once(source,'symmetrix_operator_r0_coordinate_reverse_threads_per_block_v1 = 256;','symmetrix_operator_r0_coordinate_reverse_threads_per_block_v1 = 128;')

def lower_gradients(source):
    from .xl_harmonic_lowering import cuda_helper
    old='''        if (lane == 0 && edge_active && gradients == nullptr)
            direct_harmonic_gradients(
                args.coordinates,
                args.coordinates_are_unit ? sizeof(float) : sizeof(double),
                args.coordinates_are_unit, coordinate_offset,
                args.radius[edge], direct_gradients);'''
    source=replace_once(source,old,'''        if (edge_active && gradients == nullptr)
            cooperative_gradients(harmonics+edge*harmonic_count,args.radius[edge],lane,direct_gradients);''')
    at=source.index('extern "C" __global__ __launch_bounds__(coordinate_reverse_threads_per_block)')
    return source[:at]+cuda_helper()+'\n'+source[at:]
