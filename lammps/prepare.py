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
    parser.add_argument(
        "--spline-rows", action=argparse.BooleanOptionalAction, default=True,
        help="build Small/Medium readers with automatic spline-row sharing (default); "
             "use --no-spline-rows for the original Small benchmark modules",
    )
    parser.add_argument("--base-modules", type=Path, help="reuse qualified Small CUDA sources with --spline-rows")
    parser.add_argument("--medium-edgewarp8", action="store_true",
                        help="use the FP64 V100 vector R1 reverse kernel for qualified Medium exports")
    args = parser.parse_args()
    if version("symmetrix-xl") != "0.2.0":
        parser.error("install Symmetrix-XL 0.2.0")
    if args.medium_edgewarp8 and not args.spline_rows:
        parser.error("--medium-edgewarp8 requires the spline-row builder")
    if args.spline_rows:
        from mace_md_lab.xl_rows import build
        build(args.model, args.out, args.arch, args.base_modules, medium_edgewarp8=args.medium_edgewarp8)
        return
    if args.base_modules:
        parser.error("--base-modules cannot be used with --no-spline-rows")
    if (args.out / "spline-rows.json").exists():
        parser.error("choose a separate output directory for --no-spline-rows; this one contains shared-row modules")
    for stage in (["r0", "m1", "m0"] if args.with_m0 else ["r0", "m1"]):
        xl_product.build(args.model, args.out, stage, arch=args.arch, upstream_only=True)
    xl_r0_algorithm.build(args.model, args.out, "tilegrad", arch=args.arch)
    for variant in ("upstream", "edgewarp8"):
        xl_r1_algorithm.build(args.model, args.out, variant, arch=args.arch)


if __name__ == "__main__":
    main()
