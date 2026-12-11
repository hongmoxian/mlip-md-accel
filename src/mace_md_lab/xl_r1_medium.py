"""Warp-owned edges for the XL 0.2.0 scalar/vector R1 reverse kernel."""

from pathlib import Path
import re


# These identify the coupling paths and their layout, independent of fitted weights.
VECTOR_PROGRAM = "sha256:5a074e75b142c103b031a1909b736f366f3e103e4e6f58d4a4364170548bd6dd"
VECTOR_LAYOUT = "sha256:db0d13eac2be2f5fad0e6e987c06eb17bbc36f7a3922db460eecd1de8f506f77"


def register_l2_contractions(contractions, *, l2=True, registers=True):
    """Cache receiver adjoints at L2 and accumulate four per-channel source gradients."""
    load = (r"static_cast<const Scalar\*>\(source_args.output_adjoint\)\[\s*"
            r"(\(static_cast<std::size_t>\(receiver\) \* 40 \+ \d+\) \* \(128\) \+ channel)\]")
    loads = len(re.findall(load, contractions))
    if l2:
        contractions = re.sub(load, r"__ldcg(static_cast<const Scalar*>(source_args.output_adjoint) + (\1))",
                              contractions)
    if loads != 40:
        raise ValueError("Unexpected XL vector adjoint load layout")
    if not registers:
        return contractions
    contractions, updates = re.subn(r"source_values\[([0-3]) \* 128 \+ channel\] \+=",
                                    r"local_src_\1 +=", contractions)
    if loads != 40 or updates != 76 or "source_values[" in contractions:
        raise ValueError("Unexpected XL vector adjoint load or gradient update layout")
    # The caller inserts 16 spaces before the first line of contractions.
    initial = "\n                ".join(f"Scalar local_src_{i} = source_values[{i}*128 + channel];" for i in range(4))
    stores = "".join(f"\n                source_values[{i}*128 + channel] = local_src_{i};" for i in range(4))
    return initial + "\n                " + contractions + stores


def vector_edgewarp8_source(source, contract, arch, *, l2_registers=False, l2=None, registers=None):
    """Retain the generated contractions and change how the fused reverse work is scheduled."""
    explicit = l2 is not None or registers is not None
    if l2_registers or explicit:
        if arch not in (70, 80) or not any(f"using Scalar = {t};" in source for t in ("float", "double")):
            raise ValueError("L2/register edgewarp8 expects FP32 or FP64 for sm_70 or sm_80")
    elif arch != 70 or "using Scalar = double;" not in source:
        raise ValueError("Medium edgewarp8 requires FP64 on sm_70")
    if (contract["fingerprint"], contract["structure_fingerprint"]) != (VECTOR_PROGRAM, VECTOR_LAYOUT):
        raise ValueError("Medium edgewarp8 requires the qualified 128x0e + 128x1o R1 program")

    entry = ('extern "C" __global__ __launch_bounds__(reverse_threads_per_block)\n'
             'void symmetrix_factorized_reverse_fused_v2(')
    if source.count(entry) != 1:
        raise ValueError("Unexpected XL fused reverse entry point")
    start = source.index(entry)
    end = source.index('extern "C" __global__', start + len(entry))
    original = source[start:end]
    loop = ('for (std::int32_t channel = threadIdx.x; channel < 128;\n'
            '                 channel += blockDim.x) {\n')
    tail = '\n            }\n            }\n            for (std::int32_t offset = 16;'
    if original.count(loop) != 1 or original.count(tail) != 1 or 'source_values[512]' not in original:
        raise ValueError("Unexpected XL vector R1 contraction layout")
    contractions = original.split(loop)[1].split(tail)[0]
    if "using Scalar = double;" in source:
        # The FP64 generator reads global source features; the FP32 generator already stages them.
        pattern = r'neighbor_features\[\(source_offset \+ ([0-3])\) \* 128 \+ channel\]'
        contractions, count = re.subn(pattern, r'source_features[\1 * 128 + channel]', contractions)
        if count != 76 or 'neighbor_features[' in contractions:
            raise ValueError("Unexpected XL vector R1 feature addressing")
    elif contractions.count("source_features[") != 76 or "neighbor_features[" in contractions:
        raise ValueError("Unexpected XL FP32 staged vector R1 features")
    if l2_registers or explicit:
        contractions = register_l2_contractions(
            contractions, l2=l2_registers if l2 is None else l2,
            registers=l2_registers if registers is None else registers)

    kernel = Path(__file__).with_name("edgewarp8_medium.cu.in").read_text()
    marker = "@XL_VECTOR_CONTRACTIONS@"
    if kernel.count(marker) != 1:
        raise ValueError("Expected one insertion point for the XL contractions")
    source = source[:start] + kernel.replace(marker, contractions) + source[end:]
    launch = "symmetrix_factorized_reverse_threads_per_block =\n    64;"
    if source.count(launch) != 1:
        raise ValueError("Unexpected XL reverse launch metadata")
    return source.replace(launch, launch.replace("64;", "256;"))
