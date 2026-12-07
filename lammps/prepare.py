"""Build native XL modules for a compact MACE export."""
import argparse
from importlib.metadata import version
from pathlib import Path

from mace_md_lab import xl_product, xl_r0_algorithm, xl_r1_algorithm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arch", choices=(70, 120), type=int, required=True)
    parser.add_argument("--with-m0", action="store_true", help="include the upstream Cu benchmark M0")
    parser.add_argument("--spline-rows", action="store_true", help="build the shared Small/Medium spline readers")
    parser.add_argument("--base-modules", type=Path, help="reuse qualified Small CUDA sources with --spline-rows")
    args = parser.parse_args()
    if version("symmetrix-xl") != "0.2.0":
        parser.error("install Symmetrix-XL 0.2.0")
    if args.spline_rows:
        from mace_md_lab.xl_rows import build
        build(args.model, args.out, args.arch, args.base_modules)
        return
    if args.base_modules:
        parser.error("--base-modules requires --spline-rows")
    for stage in (["r0", "m1", "m0"] if args.with_m0 else ["r0", "m1"]):
        xl_product.build(args.model, args.out, stage, arch=args.arch, upstream_only=True)
    xl_r0_algorithm.build(args.model, args.out, "tilegrad", arch=args.arch)
    for variant in ("upstream", "edgewarp8"):
        xl_r1_algorithm.build(args.model, args.out, variant, arch=args.arch)


if __name__ == "__main__":
    main()
