"""Exact alternatives for the OMAT medium FP32 R1 reverse, leaving the other kernel bodies intact."""
import re

ENTRY = 'extern "C" __global__ __launch_bounds__(256)\nvoid symmetrix_factorized_reverse_fused_v2('
NEXT = 'extern "C" __global__'
CHANNEL_LOOP = "for (int channel = lane; channel < 128; channel += 32)"
THREADS = "symmetrix_factorized_reverse_threads_per_block =\n    256;"

def once(text,old,new):
    if text.count(old)!=1: raise ValueError(old)
    return text.replace(old,new)

def split_edge_groups(k):
    # All 64 threads of one team take the same edge/cutoff branches. Each team
    # has its own named barrier (barrier 0 is reserved for __syncthreads).
    k=once(k,"const int warp = threadIdx.x / 32;","""const int warp = threadIdx.x / 32;
    constexpr int warps_per_edge = 2;
    const int team = warp / warps_per_edge;
    const int member = warp % warps_per_edge;
    __shared__ Scalar edge_force[warps][3];""")
    k=once(k,"begin+warp; slot < end; slot += warps","begin+team; slot < end; slot += warps/warps_per_edge")
    k=once(k,CHANNEL_LOOP,"for (int channel = lane + member*32; channel < 128; channel += 32*warps_per_edge)")
    start=k.index("            if (lane == 0) {\n                edge_args.directed_forces")
    end=k.index("            __syncwarp();",start)+len("            __syncwarp();")
    return k[:start]+'''            if (lane == 0) {
                edge_force[warp][0] = local_force_x;
                edge_force[warp][1] = local_force_y;
                edge_force[warp][2] = local_force_z;
            }
            asm volatile("bar.sync %0, 64;" :: "r"(1+team) : "memory");
            if (member == 0 && lane == 0) {
                #pragma unroll
                for (int d=0; d<3; ++d)
                    edge_args.directed_forces[coordinate_offset+d] -=
                        double(edge_force[warp][d] + edge_force[warp+1][d]);
            }
            asm volatile("bar.sync %0, 64;" :: "r"(1+team) : "memory");'''+k[end:]

def build(source,variant):
    prefix,body=source.split(ENTRY)
    kernel,tail=body.split(NEXT,1)
    kernel=ENTRY+kernel
    if variant=="warp4":
        kernel=once(kernel,"__launch_bounds__(256)","__launch_bounds__(128)")
        kernel=once(kernel,"int warps = 8,","int warps = 4,")
        # The loader reads this separate ABI symbol for its thread-block size.
        source=prefix+kernel+NEXT+tail
        return once(source,THREADS,THREADS.replace("256;","128;"))
    if variant=="warp-pair":
        kernel=split_edge_groups(kernel)
    elif variant=="adj-l2":
        # Stream the receiver adjoint with the L2-only cache hint. The radial
        # coefficient and geometry loads keep their original cache policy.
        pattern=r'static_cast<const Scalar\*>\(source_args.output_adjoint\)\[\s*(\(static_cast<std::size_t>\(receiver\) \* 40 \+ \d+\) \* \(128\) \+ channel)\]'
        kernel,count=re.subn(pattern,r'__ldcg(static_cast<const Scalar*>(source_args.output_adjoint) + (\1))',kernel)
        assert count==40,count
    elif variant=="reg":
        start,rest=kernel.split(CHANNEL_LOOP+" {\n")
        terms,end=rest.split("\n            }\n            for (int offset = 16;",1)
        terms,count=re.subn(r'source_values\[([0-3]) \* 128 \+ channel\] \+=',r'local_src_\1 +=',terms)
        assert count==76,count
        init="".join(f"                Scalar local_src_{i} = source_values[{i}*128 + channel];\n" for i in range(4))
        store="".join(f"\n                source_values[{i}*128 + channel] = local_src_{i};" for i in range(4))
        kernel=start+CHANNEL_LOOP+" {\n"+init+terms+store+"\n            }\n            for (int offset = 16;"+end
    else: raise ValueError(variant)
    return prefix+kernel+NEXT+tail
