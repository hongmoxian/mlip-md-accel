# Symmetrix-XL benchmark result index

This directory collects benchmark memos and CSV result tables authored by
Jincheng Liu in `/home/liujc/liujc/symmetrix-xl/results/`. They are copied
verbatim for provenance. See `contrib/liujc-symmetrix-xl/SOURCES.md` for author
and path attribution.

## Documents

| File | Subject |
|---|---|
| `JET-MLIPs-COMPARISON.md` | JET-MLIPs vs Symmetrix-XL + mlip-md-accel LAMMPS comparison; includes the RTX 4090 FP32 graph-path breakdown and the fusion priority notes |
| `BENCHMARK_MEMO.md` | Cross-platform MACE/LAMMPS benchmark conditions and source paths |
| `MACE-LAMMPS-BENCHMARK-MEMO-2026-12-09.md` | Detailed 2026-12-09 GPU comparison memo |
| `MACE-LAMMPS-seven-methods-ms-per-step-2026-12-10.csv` | Seven-method ms/step table, 2026-12-10 |
| `MACE-LAMMPS-six-methods-ms-per-step-2026-12-09.csv` | Six-method ms/step table, 2026-12-09 |
| `MACE-V100-A100-4090-20261208.md` | V100/A100/RTX 4090 measurements and notes |
| `MACE-V100-A100-4090-FP32-followup.md` | FP32 follow-up measurements |
| `MEMO-MACE-LAMMPS-V100.md` | V100 LAMMPS comparison memo |
| `v100-comparison.csv` | V100 comparison data |

## Relationship to the unified Medium runtime

The memos record the experimental findings that motivated the unified Medium
runtime in this branch:

- R0: the one-pass receiver kernel wins on A100, while XL R0 can win on RTX
  4090 (see `JET-MLIPs-COMPARISON.md`, 2026-12-09 section).
- R1: the source-owned `edgewarp8` schedule with L2 loads and register
  accumulation is retained as an alternative kernel; the production preset
  uses the receiver-owned backward with shared receiver adjoints and atomic
  source updates.
- CUDA Graph replay: the JET comparison attributes a large part of JET's
  advantage to graph execution; the unified runtime keeps Pair Graph and the
  restricted NVE MD Graph as explicit options, with measurements in
  `docs/unified-medium.md`.
- Radial grid: the memos use 256/4096 point exports in different contexts;
  the unified preset remains at 8192 points and the 320-point candidate is a
  retained OMAT performance candidate, not the default numerical preset.
