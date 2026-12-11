"""Independent, row-aware Medium kernels for the pre-Graph ablation.

Generated sources and cubins belong in a private build directory. No CUDA Graph
capture is performed by this module. Receiver reverse kernels require the local,
contiguous receiver list used by single-rank no_domain_decomposition execution.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .xl_r0_algorithm import channel_first_gradient, forward_source
from .xl_r1_medium import vector_edgewarp8_source


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unrecognized XL 0.2.0 source near {old[:100]!r}")
    return source.replace(old, new)


def r0_receiver_reverse(source):
    """Stage one receiver's adjoints once for all its incident edges."""
    start = source.index("void symmetrix_r0_coordinate_reverse_v1(")
    body = source[start:]
    left = body.index("    const int edge_team")
    right = body.index("        int neighbor_type", left)
    body = body[:left] + """    constexpr int width=32, teams=coordinate_reverse_threads_per_block/width;
    __shared__ Scalar recv_grad[16*128];
    const int edge_team=threadIdx.x/width;
    const int lane=threadIdx.x%width;
    for(long long receiver=blockIdx.x;receiver<args.num_nodes;receiver+=gridDim.x){
        for(int i=threadIdx.x;i<16*128;i+=blockDim.x)
            recv_grad[i]=output_adjoint[receiver*16*128+i];
        __syncthreads();
        const int receiver_type=args.type_to_active[args.node_types[receiver]];
        const int begin=args.first_neigh[receiver], end=begin+args.num_neigh[receiver];
        for (int edge=begin+edge_team;edge<end;edge+=teams) {
        const bool edge_active=edge_is_active(args.cutoff,args.radius[edge]);
""" + body[right:]
    body = replace_once(body, """            receiver = static_cast<long long>(args.edge_receivers[edge])
                -args.receiver_base;
            receiver_type = args.type_to_active[args.node_types[receiver]];
""", "")
    body = body.replace("edge_vector_length", "width")
    body, count = re.subn(
        r"output_adjoint\[\s*\(receiver\*harmonic_count\+(\d+)\+m\)\*channel_count\+c\]",
        r"recv_grad[(\1+m)*channel_count+c]", body)
    if count != 4:
        raise ValueError("Unexpected R0 adjoint layout")
    body = replace_once(body, "        subgroup_sync(width);\n    }\n}",
                        "        subgroup_sync(width);\n        }\n        __syncthreads();\n    }\n}")
    return source[:start] + body


def r1_receiver_reverse(source):
    """Receiver-owned backward; source gradients use FP32/FP64 atomics.

    This replaces the source-owned edgewarp schedule. Its adjoints are in shared
    memory, so an L2-load switch has no meaning on this path.
    """
    start = source.index('extern "C" __global__ __launch_bounds__(256)\n'
                         'void symmetrix_factorized_reverse_fused_v2(')
    end = source.index('extern "C" __global__', start + 12)
    body = source[start:end]
    body = replace_once(body, "__shared__ Scalar source_features[features];\n"
                        "    __shared__ Scalar partial[warps][features];",
                        "__shared__ Scalar recv_grad[40*128];\n    __shared__ int bounds[2];")
    left = body.index("    Scalar* source_values =")
    right = body.index("            const int edge_type", left)
    body = body[:left] + """    for (int receiver=blockIdx.x;receiver<edge_args.num_nodes;receiver+=gridDim.x) {
        // R1 forward already requires contiguous, ordered receiver rows.
        if (threadIdx.x<2) {
            int lo=0, hi=edge_args.num_edges, target=receiver+threadIdx.x;
            while(lo<hi) {int mid=lo+(hi-lo)/2;if(edge_args.edge_receivers[mid]<target)lo=mid+1;else hi=mid;}
            bounds[threadIdx.x]=lo;
        }
        for(int i=threadIdx.x;i<40*128;i+=blockDim.x)
            recv_grad[i]=static_cast<const Scalar*>(edge_args.output_adjoint)[receiver*5120LL+i];
        __syncthreads();
        const int receiver_type=edge_args.type_to_active[edge_args.node_types[receiver]];
        for(int edge=bounds[0]+warp;edge<bounds[1];edge+=warps) {
            const double radius=edge_args.radius[edge];
            if(!edge_is_active(edge_args.cutoff,radius)) continue;
            const int source=edge_args.neigh_indices[edge];
            const int source_type=edge_args.type_to_active[edge_args.neigh_types[edge]];
            const Scalar* source_features=h+source*512LL;
""" + body[right:]
    body, count = re.subn(
        r"static_cast<const Scalar\*>\(source_args.output_adjoint\)\[\s*"
        r"\(static_cast<std::size_t>\(receiver\) \* 40 \+ (\d+)\) \* \(128\) \+ channel\]",
        r"recv_grad[\1 * 128 + channel]", body)
    if count != 40:
        raise ValueError("Unexpected R1 receiver adjoints")
    for k in range(4):
        body = replace_once(body, f"Scalar local_src_{k} = source_values[{k}*128 + channel];",
                            f"Scalar local_src_{k} = Scalar(0);")
        body = replace_once(body, f"source_values[{k}*128 + channel] = local_src_{k};",
                            f"atomicAdd(source_adjoint + source*512LL + {k}*128 + channel, local_src_{k});")
    left = body.index("        for (int i = threadIdx.x; i < features;",
                      body.index("edge_args.directed_forces[coordinate_offset+2]"))
    right = body.index("        __syncthreads();", left) + len("        __syncthreads();")
    body = body[:left] + body[right:]
    if "source_values" in body or "partial[" in body:
        raise ValueError("Source-owned reduction survived receiver conversion")
    return source[:start] + body + source[end:]


def r1_forward_order(source):
    start = source.index("inline void r1_forward_owner(")
    end = source.index("inline void r1_tiled_forward_owner(", start)
    pattern = (r"(const Scalar product_\d+ = )(radial_\d+)\s*\* "
               r"(static_cast<const Scalar\*>\(args->harmonics_values\)\[edge_offset \+ \d+\])\s*\* "
               r"(static_cast<const Scalar\*>\(args->neighbor_features\)\[\(source_offset \+ \d+\) \* 128 \+ channel\]);")
    body, count = re.subn(pattern, r"\1(\2 * \4) * \3;", source[start:end])
    if count != 76:
        raise ValueError("Unexpected R1 forward multiplication layout")
    return source[:start] + body + source[end:]


def row_reader(source, stage):
    if stage == "r0":
        # Density splines keep their original layout. Only radial addressing changes.
        pattern = r"receiver_type\s*\*\s*args.active_type_count\s*\+\s*(neighbor_type|sender_type|sender)\b"
        source, count = re.subn(pattern,
            r"(args.radial.edge_types == args.active_type_count ? 0 : receiver_type*args.active_type_count)+\1", source)
        if count < 2:
            raise ValueError("Unrecognized R0 radial pair addressing")
    else:
        source = replace_once(source, "static_cast<std::size_t>(edge_type) * radial.intervals",
                              "static_cast<std::size_t>(radial.edge_types == 1 ? 0 : edge_type) * radial.intervals")
    return 'extern "C" __device__ __constant__ unsigned int mlip_xl_spline_rows_v1 = 1;\n' + source


def sources(contracts, arch=80, precision="float32"):
    from symmetrix.mace_jit_codegen import render_jit_r1_cuda_module
    from symmetrix.mace_jit_operator_codegen import (
        render_jit_m0_device_module, render_jit_m1_device_module, render_jit_r0_device_module,
    )
    if version("symmetrix-xl") != "0.2.0" or arch not in (70, 80) or precision not in ("float32", "float64"):
        raise ValueError("Unified Medium requires XL 0.2.0, sm70/sm80 and FP32/FP64")
    target = dict(target=f"sm_{arch}", precision=precision)
    r0, _ = render_jit_r0_device_module(contracts["R0"], schedule="receiver-edge16", **target)
    for marker in ("constexpr int channel_count = 128;", "constexpr int r0_l_max = 3;",
                   "constexpr int forward_threads_per_block = 32;", "symmetrix_operator_r0_edge_weight_mode_v1 = 0;"):
        if marker not in r0:
            raise ValueError(f"Unsupported R0 contract: {marker}")
    tile = forward_source(channel_first_gradient(r0), "tilegrad")
    start = tile.index('extern "C" __global__ __launch_bounds__(forward_threads_per_block)')
    end = tile.index('extern "C" __global__ __launch_bounds__(reverse_prepare_threads_per_block)', start)
    onepass = tile[:start] + Path(__file__).with_name("r0_onepass_medium.cu.in").read_text() + "\n" + tile[end:]
    r1 = render_jit_r1_cuda_module(contracts["R1"], arch, precision=precision)
    result = {"r0-upstream": r0, "r0-tilegrad": tile,
              "r0-tilegrad-receiver": r0_receiver_reverse(tile), "r0-onepass": onepass,
              "r0-receiver": r0_receiver_reverse(onepass), "r1-upstream": r1}
    for l2 in (False, True):
        for registers in (False, True):
            name = "r1-edgewarp8" + ("-l2" if l2 else "") + ("-reg" if registers else "")
            result[name] = vector_edgewarp8_source(r1, contracts["R1"], arch, l2=l2, registers=registers)
    result["r1-receiver"] = r1_receiver_reverse(result["r1-edgewarp8-reg"])
    result["r1-receiver-order"] = r1_forward_order(result["r1-receiver"])
    result["r1-edgewarp8-l2-reg-order"] = r1_forward_order(result["r1-edgewarp8-l2-reg"])
    result = {key: row_reader(value, key[:2]) for key, value in result.items()}
    result["m0-upstream"], _ = render_jit_m0_device_module(contracts["M0"], schedule="chunk32", **target)
    result["m1-upstream"], _ = render_jit_m1_device_module(contracts["M1"], schedule="chunk32", **target)
    return result


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def build(compact, directory, arch=80, precision="float32", jobs=2):
    compact, directory = Path(compact).resolve(), Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(f"Choose a fresh module directory: {directory}")
    modules = sources(json.loads(compact.read_text())["execution_contracts"], arch, precision)
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=1, compact_sha256=digest(compact), arch=f"sm_{arch}", dtype=precision,
                    graph_replay=False, domain="single-rank-local", modules={},
                    compiler=subprocess.check_output(["nvcc", "--version"], text=True))
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary)/"modules"
        stage.mkdir(mode=0o700)
        def compile_one(item):
            name, source = item
            output = stage/name
            output.mkdir()
            stem = "pack-" + name[:2] if name.startswith(("r0-", "r1-")) else name
            cu = output/(stem + ".cu")
            cu.write_text(source)
            cubin = cu.with_suffix(".cubin")
            subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{arch}", "-cubin", cu, "-o", cubin], check=True)
            return name, dict(path=str(cubin.relative_to(stage)), source_sha256=digest(cu), cubin_sha256=digest(cubin))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            manifest["modules"] = dict(pool.map(compile_one, modules.items()))
        (stage/"unified.json").write_text(json.dumps(manifest, indent=2)+"\n")
        stage.rename(directory)


def artifacts(directory, compact):
    directory = Path(directory).resolve()
    metadata = json.loads((directory/"unified.json").read_text())
    if metadata["schema"] != 1 or metadata["compact_sha256"] != digest(compact):
        raise ValueError("Unified modules and compact model do not match")
    paths = {}
    for name, item in metadata["modules"].items():
        path = directory/item["path"]
        if not path.resolve().is_relative_to(directory) or digest(path) != item["cubin_sha256"]:
            raise ValueError(f"Module checksum/path mismatch: {name}")
        paths[name] = path
    return metadata, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--arch", type=int, choices=(70, 80), default=80)
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    build(args.compact, args.directory, args.arch, args.precision, args.jobs)
