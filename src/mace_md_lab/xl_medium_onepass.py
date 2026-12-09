"""Dense-row XL 0.2.0 modules for Medium R0 one-pass and R1 edgewarp8 L2/register accumulation."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .xl_r0_algorithm import channel_first_gradient
from .xl_r1_medium import vector_edgewarp8_source


def sources(contracts, arch, precision):
    from symmetrix.mace_jit_codegen import render_jit_r1_cuda_module
    from symmetrix.mace_jit_operator_codegen import (
        render_jit_m0_device_module, render_jit_m1_device_module, render_jit_r0_device_module,
    )

    if version("symmetrix-xl") != "0.2.0" or arch not in (70, 80) or precision not in ("float32", "float64"):
        raise ValueError("Medium one-pass requires XL 0.2.0, sm_70 or sm_80, and float32 or float64")
    target = dict(target=f"sm_{arch}", precision=precision)
    r1 = render_jit_r1_cuda_module(contracts["R1"], arch, precision=precision)
    reverse = vector_edgewarp8_source(r1, contracts["R1"], arch, l2_registers=True)
    r0, _ = render_jit_r0_device_module(contracts["R0"], schedule="receiver-edge16", **target)
    for marker in ("constexpr int channel_count = 128;", "constexpr int r0_l_max = 3;",
                   "constexpr int forward_threads_per_block = 32;", "symmetrix_operator_r0_edge_weight_mode_v1 = 0;"):
        if marker not in r0:
            raise ValueError(f"Unsupported Medium R0 layout: missing {marker}")
    gradient = channel_first_gradient(r0)
    entry = 'extern "C" __global__ __launch_bounds__(forward_threads_per_block)'
    next_entry = 'extern "C" __global__ __launch_bounds__(reverse_prepare_threads_per_block)'
    before, body = gradient.split(entry)
    _, after = body.split(next_entry)
    kernel = Path(__file__).with_name("r0_onepass_medium.cu.in").read_text()
    onepass = before + "\n" + kernel + "\n" + next_entry + after
    m1, _ = render_jit_m1_device_module(contracts["M1"], schedule="chunk32", **target)
    modules = {"r0-upstream": r0, "r1-upstream": r1, "r0-onepass": onepass,
               "r1-edgewarp8-l2-reg": reverse, "m1-upstream": m1}
    if precision == "float32":
        # The single-rank FP32 capacity path uses M0. The FP32 MPI speed path uses M1.
        modules["m0-upstream"], _ = render_jit_m0_device_module(contracts["M0"], schedule="chunk32", **target)
    return modules


def build(compact, directory, arch, precision):
    payload = Path(compact).read_bytes()
    modules = sources(json.loads(payload)["execution_contracts"], arch, precision)
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(f"Choose a new module directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=1, arch=f"sm_{arch}", dtype=precision, compact_sha256=sha256(payload).hexdigest(),
                    modules={})
    # Publish only a complete bundle, including a control built for the same export and dtype.
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "modules"
        stage.mkdir()
        for name, source in modules.items():
            cu = stage / (name + ".cu")
            cu.write_text(source)
            cubin = cu.with_suffix(".cubin")
            subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{arch}", "-cubin", cu, "-o", cubin],
                           check=True)
            manifest["modules"][name] = dict(source_sha256=sha256(cu.read_bytes()).hexdigest(),
                                             cubin_sha256=sha256(cubin.read_bytes()).hexdigest())
        (stage / "medium-onepass.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(directory)
