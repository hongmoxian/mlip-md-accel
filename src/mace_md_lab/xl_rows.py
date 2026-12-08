"""Build the two XL spline readers for the exact compact model supplied by the caller."""

import atexit
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
import subprocess

from . import xl_product, xl_r0_algorithm, xl_r1_algorithm


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unrecognized XL spline reader near {old!r}")
    return source.replace(old, new)


def _build(compact, directory, arch, base_modules, medium_edgewarp8):
    from symmetrix.mace_jit_codegen import render_jit_r1_cuda_module

    compact, directory = Path(compact), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "spline-rows.json"
    contracts = json.loads(compact.read_text())["execution_contracts"]
    c = contracts["R1"]
    standard_r1 = render_jit_r1_cuda_module(c, arch, precision="float64")
    r1 = standard_r1
    schedule = "xl-generated"
    if medium_edgewarp8:
        from .xl_r1_medium import vector_edgewarp8_source
        if base_modules:
            raise ValueError("Medium edgewarp8 builds its own modules; --base-modules supplies Small modules")
        r1 = vector_edgewarp8_source(standard_r1, c, arch)
        schedule = "vector-edgewarp8"
    if base_modules:
        for stem in ("m0-upstream", "m1-upstream", "r0-upstream", "r0-tilegrad", "r1-edgewarp8"):
            base = Path(base_modules) / stem
            info = json.loads(base.with_suffix(".json").read_text())
            if info["compact_sha256"] != digest(compact) or any(
                info[key] != digest(base.with_suffix(ext))
                for key, ext in (("source_sha256", ".cu"), ("cubin_sha256", ".cubin"))
            ):
                raise ValueError(f"Base module {stem} does not match its manifest and model")
            for ext in (".cu", ".cubin", ".json"):
                copyfile(base.with_suffix(ext), directory / (stem + ext))
    else:
        for stage in ("m0", "m1", "r0"):
            xl_product.build(compact, directory, stage, arch=arch, upstream_only=True)
        xl_r0_algorithm.build(compact, directory, "tilegrad", arch=arch)
    r0 = (directory / "r0-tilegrad.cu").read_text()
    # Current and grouped tilegrad forward variants share the same logical pair.
    formula = r"(\w+)\s*\*\s*args\.active_type_count\s*\+\s*(args\.type_to_active\[args\.neigh_types\[e\]\]|neighbor_type|sender_type)"
    r0, matches = re.subn(formula, r"(args.radial.edge_types == args.active_type_count ? 0 : \1*args.active_type_count)+\2", r0)
    if matches != 2:
        raise ValueError("Unknown R0 forward or reverse pair addressing")
    scalar = (c["structure_fingerprint"] == xl_r1_algorithm.CONTRACT and
              c["fingerprint"] == xl_r1_algorithm.SCALAR_PROGRAM)
    reference = directory / "r1-upstream.cu"
    reference.write_text(standard_r1)
    ref_binary = reference.with_suffix(".cubin")
    subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{arch}", "-cubin", reference, "-o", ref_binary], check=True)
    ref_binary.with_suffix(".json").write_text(json.dumps(dict(compact_sha256=digest(compact),
        cubin_sha256=digest(ref_binary), source_sha256=digest(reference), structure=c["structure_fingerprint"],
        variant="upstream"), indent=2) + "\n")
    if scalar:
        schedule = "edgewarp8"
        if not base_modules:
            xl_r1_algorithm.build(compact, directory, "edgewarp8", arch=arch)
        r1 = (directory / "r1-edgewarp8.cu").read_text()
    r1 = replace_once(r1, "static_cast<std::size_t>(edge_type) * radial.intervals",
                      "static_cast<std::size_t>(radial.edge_types == 1 ? 0 : edge_type) * radial.intervals")
    binaries = {}
    for stage, source in (("r0", r0), ("r1", r1)):
        cu = directory / f"pack-{stage}.cu"
        marker_source = 'extern "C" __device__ __constant__ unsigned int mlip_xl_spline_rows_v1 = 1;\n'
        cu.write_text(marker_source + source)
        binary = cu.with_suffix(".cubin")
        subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{arch}", "-cubin", cu, "-o", binary], check=True)
        binaries[stage] = digest(binary)
    manifest = dict(schema=1, compact_sha256=digest(compact), arch=f"sm_{arch}", dtype="float64",
                    r1_schedule=schedule, binaries=binaries)
    marker.write_text(json.dumps(manifest, indent=2) + "\n")


def artifacts(compact, directory):
    directory = Path(directory).resolve()
    meta = json.loads((directory / "spline-rows.json").read_text())
    if meta["schema"] != 1 or meta["dtype"] != "float64" or meta["compact_sha256"] != digest(compact):
        raise ValueError("Spline modules and compact model do not match")
    result = {key: directory / f"pack-{key}.cubin" for key in ("r0", "r1")}
    if any(meta["binaries"].get(k) != digest(p) for k, p in result.items()):
        raise ValueError("Spline module checksum mismatch")
    return result


def calculator_class():
    """Use the row-aware native wheel, or the matching private core from the LAMMPS build."""
    from symmetrix import Symmetrix, load_backend
    stock = load_backend("cuda12-sm70")
    if hasattr(stock.MACEKokkos, "mlip_spline_rows_abi"):
        return Symmetrix

    try:
        import _mlip_xl_rows as backend
    except ModuleNotFoundError as error:
        raise RuntimeError("Install row-aware XL bindings or add the directory built by build_xl_rows.py to PYTHONPATH") from error
    backend.initialize()
    if not getattr(backend, "_finalizer_registered", False):
        atexit.register(backend.finalize)
        backend._finalizer_registered = True

    class RowSymmetrix(Symmetrix):
        @staticmethod
        def _native_evaluator_class(model_type, dtype):
            if model_type != "MACE" or dtype != "float64":
                raise ValueError("Packed XL models require the registered FP64 MACE evaluator")
            return backend.MACEKokkos

    return RowSymmetrix


def install(calc, compact, directory):
    paths = artifacts(compact, directory)
    native = calc.evaluator
    if getattr(native, "mlip_spline_rows_abi", None) != 1:
        raise RuntimeError("Rebuild the XL core with xl-spline-rows.patch")
    native._load_r0_device_module(str(paths["r0"]), 4, False, "receiver-edge16")
    native._load_jit_cuda_plugin(str(paths["r1"]), 8)
    if (not native.r0_device_module_ready or not native.jit_cuda_plugin_ready
            or Path(native.r0_device_module_path).resolve() != paths["r0"]
            or Path(native.jit_cuda_plugin_path).resolve() != paths["r1"]):
        raise RuntimeError("XL did not activate both matching spline readers")
    return paths


def build(compact, directory, arch=70, base_modules=None, *, medium_edgewarp8=False):
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Supply a new output directory: {directory}")
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "modules"
        _build(compact, stage, arch, base_modules, medium_edgewarp8)
        stage.rename(directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--arch", type=int, default=70)
    p.add_argument("--base-modules", type=Path)
    p.add_argument("--medium-edgewarp8", action="store_true", help="use the V100 vector R1 reverse kernel")
    args = p.parse_args()
    build(args.compact, args.directory, args.arch, args.base_modules, medium_edgewarp8=args.medium_edgewarp8)
