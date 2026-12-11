"""Build native XL modules for a compact MACE export."""
import argparse
from importlib.metadata import version
from pathlib import Path

from mace_md_lab import xl_product, xl_r0_algorithm, xl_r1_algorithm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arch", choices=(70, 80, 120), type=int, required=True)
    parser.add_argument("--with-m0", action="store_true", help="include the upstream Cu benchmark M0")
    parser.add_argument(
        "--spline-rows", action=argparse.BooleanOptionalAction, default=None,
        help="build Small/Medium readers with automatic spline-row sharing (default); "
             "use --no-spline-rows for the original Small benchmark modules",
    )
    parser.add_argument("--base-modules", type=Path, help="reuse qualified Small CUDA sources with --spline-rows")
    parser.add_argument("--medium-edgewarp8", action="store_true",
                        help="use the FP64 V100 vector R1 reverse kernel for qualified Medium exports")
    parser.add_argument("--medium-onepass-l2-reg", action="store_true",
                        help="build dense Medium R0 one-pass and R1 edgewarp8 L2/register modules (sm_70, sm_80)")
    parser.add_argument("--unified-medium", action="store_true",
                        help="build independent row-aware Medium ablation modules, without Graph replay")
    parser.add_argument("--precision", choices=("float32", "float64"),
                        help="precision for --medium-onepass-l2-reg (default: float32)")
    args = parser.parse_args()
    if version("symmetrix-xl") != "0.2.0":
        parser.error("install Symmetrix-XL 0.2.0")
    if args.unified_medium:
        if (args.arch not in (70,80) or args.medium_onepass_l2_reg or args.medium_edgewarp8
                or args.base_modules or args.with_m0 or args.spline_rows is False):
            parser.error("--unified-medium builds its own row-aware sm70/sm80 Medium bundle; omit other module flags")
        from mace_md_lab.xl_unified import build
        build(args.model,args.out,args.arch,args.precision or "float32")
        return
    if args.medium_onepass_l2_reg:
        if args.arch not in (70, 80) or args.medium_edgewarp8 or args.spline_rows or args.base_modules or args.with_m0:
            parser.error("--medium-onepass-l2-reg builds its own dense sm_70/sm_80 bundle; omit other module selection flags")
        from mace_md_lab.xl_medium_onepass import build
        build(args.model, args.out, args.arch, args.precision or "float32")
        return
    if args.arch == 80 or args.precision is not None:
        parser.error("--arch 80 and explicit --precision are available with --medium-onepass-l2-reg")
    if (args.out / "medium-onepass.json").exists():
        parser.error("choose a separate directory for the existing Medium one-pass bundle")
    if args.medium_edgewarp8 and args.spline_rows is False:
        parser.error("--medium-edgewarp8 requires the spline-row builder")
    if args.spline_rows is not False:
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
