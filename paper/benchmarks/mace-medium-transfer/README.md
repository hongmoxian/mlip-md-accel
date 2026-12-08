# Medium model transfer on V100

Both LAMMPS routes use the original OFF23 Medium and OMAT-0 Medium checkpoint weights. The native route evaluates the radial networks and their analytical distance derivatives. The XL route uses Symmetrix-XL 0.2.0 with 8,192 spline knots, generated Medium vector-message kernels and an exact spline-row comparison.

## Measured MD steps

Times are milliseconds per complete step on one Tesla V100-SXM2-16GB with one MPI rank, FP64, a 0.5 fs timestep and pair energy and all six configurational stress components requested every step. For each model and ensemble, the three routes ran in the same GPU allocation. Each process warmed up for 128 steps and then timed three consecutive 256-step windows. The table gives medians and ratios of medians. Both inputs start with a tilt and a 300 K velocity initialization using seed 80931. Fully flexible NPT uses `fix npt temp 300 300 0.1 tri 1 1 1.0` in metal units.

| Model and input | Ensemble | Official ML-IAP | 5+4 | 5+4 + XL | Official / 5+4 | Official / (5+4 + XL) |
|---|---|---:|---:|---:|---:|---:|
| OFF23 Medium, water, 24 atoms | NVE | 22.409 | 2.180 | 1.928 | 10.28× | 11.62× |
| OFF23 Medium, water, 24 atoms | NPT | 23.121 | 2.169 | 2.161 | 10.66× | 10.70× |
| OMAT-0 Medium, SrTiO3, 40 atoms | NVE | 24.713 | 3.529 | 2.574 | 7.00× | 9.60× |
| OMAT-0 Medium, SrTiO3, 40 atoms | NPT | 24.634 | 3.544 | 2.568 | 6.95× | 9.59× |

OFF23 fully flexible NPT had overlapping timings. The three native windows took 2.169, 2.157 and 7.004 ms/step, and the three XL windows took 3.794, 2.143 and 2.161 ms/step. These data resolve a large gain over the official baseline but do not resolve an incremental XL speedup under OFF23 NPT.

## Process memory

Peak memory in MiB is the maximum across three fresh processes per route and ensemble, sampled every 50 ms by GPU UUID and process ID. Each of these independent processes ran 16 warmup steps and 64 measured steps. This series also compares the same XL executable and modules with row sharing enabled and disabled.

| Model and input | Ensemble | Official | 5+4 | XL dense | XL with row sharing |
|---|---|---:|---:|---:|---:|
| OFF23 Medium, water, 24 atoms | NVE | 792 | 1032 | 2172 | 1532 |
| OFF23 Medium, water, 24 atoms | NPT | 792 | 1032 | 2172 | 1532 |
| OMAT-0 Medium, SrTiO3, 40 atoms | NVE | 1146 | 1108 | 3828 | 3828 |
| OMAT-0 Medium, SrTiO3, 40 atoms | NPT | 1146 | 1108 | 3828 | 3828 |

- OFF23 with H and O retained all 4 first-layer rows and used a single physical second-layer row for three logical pair rows. This saved 671,006,720 bytes of spline storage.
- OMAT with Sr, Ti and O retained all 9 first-layer rows and all 6 second-layer rows. The species-dependent Agnesi transform gives different radial functions for these pairs. The row checks retained the dense tables and reported zero saved bytes.

## Accuracy and transfer details

The official MACE calculator evaluated each final geometry using the positions and instantaneous cell from the LAMMPS dump. The fresh-process series also checked the initial state. Maximum terminal errors across the tested XL shared-row runs were 1.15e-08 eV/atom in energy, 1.01e-07 eV/Å in force and 1.12e-09 eV/Å³ in stress. The long trajectory checks use step 896. NPT checks include the actual change in cell shape.

Native OFF23 uses its eight Bessel functions and applies the first interaction's element selector to the aggregated message. Native OMAT propagates the derivative through the Agnesi coordinate and physical cutoff, and accumulates radial adjoints from both message and density branches. Its receiver density normalization and ZBL contribution remain in the force and virial. Both models use the vector-sender Medium second layer. The source kernels specialized to scalar-only Small senders do not represent this layer.

The patched XL pair caches the full LAMMPS candidate list for tilted or deforming cells. On a neighbor rebuild it records the periodic ghost indices again. Between rebuilds it updates vectors and distances from their current positions. The narrower inner list is retained for stationary orthogonal boxes.

## Reproduce

Follow the [XL build instructions](../../../docs/xl.md). For OFF23 select `--chemical-symbols H O` on export and `--case water24` on launch. For OMAT use `--chemical-symbols Sr Ti O` and `--case sto40`. Export and build a separate module directory for each checkpoint. Run `lammps/run.py` with `--route C --sampler pair`; for fully flexible NPT also select `--ensemble npt --reuse-changing-cell`. Set `MLIP_XL_SPLINE_ROWS=off` for the dense control. The checkpoint route uses [pair_style ase54](../../../lammps/native_mace_gpu/ase54/README.md).

Run `python check_radial.py OFF.model OMAT.model` in the CUDA environment to compare the message outputs, density outputs and distance derivatives directly with the checkpoint. The same check accepts both MP-0 checkpoints.

The [window data](windows.csv) include the 48 fresh-process and 36 continuous-window timings, memory samples and independent accuracy checks. The final-frame columns in the continuous series apply to the end of its third window.
