# Sources for contributed Symmetrix-XL kernel experiments

This directory contains a curated copy of experiment scripts and result notes
authored by Jincheng Liu (liujc) in the local Symmetrix-XL workspace. They are
included here for reproducibility and provenance, together with the unified
Medium runtime in this branch.

## Author and origin

- Original author: Jincheng Liu
- Original location: `/home/liujc/liujc/symmetrix-xl/work/runs/`
- Upstream repository: https://github.com/hongmoxian/mlip-md-accel
- Branch history for the main R0/R1 kernel work:
  - `feature/medium-r1-edgewarp8` — commit `e4912fa` / `52d80a7`
  - `feature/omat-medium-onepass-l2-reg` — commit `9325bf1`
- Copied by: Zhihong Wu, 2026-12-11

The selected experimental code was copied verbatim. The corresponding
production kernel generators are already present in the repository history
at commit `9325bf1` under `src/mace_md_lab/` (`edgewarp8_medium.cu.in`,
`r0_onepass_medium.cu.in`, `xl_medium_onepass.py`, `xl_r1_medium.py`).

## File mapping

| File in this directory | Original path |
|---|---|
| `runs/RESULTS.md` | `/home/liujc/liujc/symmetrix-xl/work/runs/r0-omat-a100/RESULTS.md` |
| `runs/measure.py` | `/home/liujc/liujc/symmetrix-xl/work/runs/r0-omat-a100/measure.py` |
| `runs/validate.py` | `/home/liujc/liujc/symmetrix-xl/work/runs/r0-omat-a100/validate.py` |
| `runs/trace_summary.py` | `/home/liujc/liujc/symmetrix-xl/work/runs/r0-omat-a100/trace_summary.py` |
| `runs/r1-omat-a100-RESULTS.md` | `/home/liujc/liujc/symmetrix-xl/work/runs/r1-omat-a100/RESULTS.md` |
| `runs/variants.py` | `/home/liujc/liujc/symmetrix-xl/work/runs/r1-omat-a100/variants.py` |
| `runs/run.py` | `/home/liujc/liujc/symmetrix-xl/work/runs/r1-omat-a100/run.py` |
| `runs/sass.py` | `/home/liujc/liujc/symmetrix-xl/work/runs/r1-omat-a100/sass.py` |
| `runs/edgewarp8-medium.cu.in` | `/home/liujc/liujc/symmetrix-xl/work/runs/edgewarp-single/scripts/edgewarp8-medium.cu.in` |

## Result documents

The `docs/symmetrix-xl-results/` directory contains the benchmark memos and
CSV result tables from `/home/liujc/liujc/symmetrix-xl/results/`. The copy is
verbatim. Those memos document the local V100, A100 and RTX 4090 comparisons,
including the JET-MLIPs speed comparison and the FP32/FP64 follow-up notes.

## License and attribution

These files are included with attribution to Jincheng Liu. They are not
rewritten as work of the unified-runtime author. Any claim derived from them
must cite the original path and the corresponding branch/commit listed above.
