# MACE NVE on 5,184-atom water and 5,000-atom SrTiO₃

All four routes run fixed-cell NVE in LAMMPS with MACE-MP-0 Small or Medium. Each step requests the potential energy, atomic forces and six configurational pressure components. The time step is 0.5 fs and all routes use FP64 on one GPU with one MPI rank.

| Route | Implementation |
|---|---|
| 1 | Official MACE unified ML-IAP model with LAMMPS/Kokkos |
| 3 | LAMMPS ase54 pair with the 5+4 evaluator |
| 4 | Upstream Symmetrix-XL 0.2.0 LAMMPS pair and library with its stock R1 artifact |
| 5 | LAMMPS 5+4 + XL with shared spline rows |

Cells below report median milliseconds per complete MD step / peak GPU process memory in MiB. Each successful run has eight fresh-process windows of 16 warmup and 64 timed steps. Peak memory is the largest per-process NVML sample across those timing windows (50 ms sampling interval). Ratios use unrounded medians on the same GPU model. A dash marks a comparison with an out-of-memory (OOM) run.

## RTX 5090

| System | Model | 1 | 3 | 4 | 5 | 1/3 | 1/4 | 1/5 | 3/5 | 4/5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Water (5,184) | Small | 230.727 / 19,806 | 130.052 / 12,418 | 66.347 / 2,528 | 40.478 / 1,752 | 1.77× | 3.48× | 5.70× | 3.21× | 1.64× |
| Water (5,184) | Medium | OOM | 242.379 / 26,046 | 119.086 / 3,508 | 100.470 / 2,346 | — | — | — | 2.41× | 1.19× |
| SrTiO₃ (5,000) | Small | 224.380 / 22,002 | 115.021 / 10,706 | 52.484 / 3,486 | 30.925 / 1,900 | 1.95× | 4.28× | 7.26× | 3.72× | 1.70× |
| SrTiO₃ (5,000) | Medium | OOM | 211.539 / 22,168 | 91.053 / 5,024 | 75.398 / 2,476 | — | — | — | 2.81× | 1.21× |

Across the 15 completed initial checks, maximum absolute deviations from the periodic FP64 reference were 6.77e-09 eV/atom for energy, 8.52e-08 eV/Å for force components and 5.94e-10 eV/Å³ for stress components.

[Summary](rtx5090-summary.csv) · [All checks and timing windows](rtx5090-windows.csv) · [Speedups](rtx5090-speedups.csv)

## Tesla V100-SXM2 (16 GB)

| System | Model | 1 | 3 | 4 | 5 | 1/3 | 1/4 | 1/5 | 3/5 | 4/5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Water (5,184) | Small | OOM | 78.368 / 12,122 | 113.113 / 2,282 | 52.486 / 1,508 | — | — | — | 1.49× | 2.16× |
| Water (5,184) | Medium | OOM | OOM | 156.913 / 3,260 | 102.579 / 2,100 | — | — | — | — | 1.53× |
| SrTiO₃ (5,000) | Small | OOM | 66.065 / 10,410 | 86.822 / 3,238 | 38.938 / 1,654 | — | — | — | 1.70× | 2.23× |
| SrTiO₃ (5,000) | Medium | OOM | OOM | 126.054 / 4,776 | 80.189 / 2,232 | — | — | — | — | 1.57× |

Across the 12 completed initial checks, maximum absolute deviations from the periodic FP64 reference were 6.77e-09 eV/atom for energy, 8.52e-08 eV/Å for force components and 5.94e-10 eV/Å³ for stress components.

[Summary](v100-lammps-summary.csv) · [All checks and timing windows](v100-lammps-windows.csv) · [Speedups](v100-lammps-speedups.csv)

## Failed-attempt memory

Each entry gives the largest observed process allocation before the CUDA allocation failure. The requested allocation can fail between samples.

| GPU | System | Model | Route | Failure stage | Observed peak before OOM (MiB) |
|---|---|---|---:|---|---:|
| RTX 5090 | Water (5,184) | Medium | 1 | Initial geometry check | 31,228 |
| RTX 5090 | SrTiO₃ (5,000) | Medium | 1 | MD window 1 | 29,978 |
| Tesla V100-SXM2 (16 GB) | Water (5,184) | Small | 1 | Initial geometry check | 13,122 |
| Tesla V100-SXM2 (16 GB) | Water (5,184) | Medium | 1 | Initial geometry check | 13,642 |
| Tesla V100-SXM2 (16 GB) | Water (5,184) | Medium | 3 | MD window 1 | 15,928 |
| Tesla V100-SXM2 (16 GB) | SrTiO₃ (5,000) | Small | 1 | Initial geometry check | 10,516 |
| Tesla V100-SXM2 (16 GB) | SrTiO₃ (5,000) | Medium | 1 | Initial geometry check | 10,540 |
| Tesla V100-SXM2 (16 GB) | SrTiO₃ (5,000) | Medium | 3 | MD window 1 | 14,116 |

[Reproduce the measurements](reproduce.md).

## Historical V100 comparison with the ASE baseline

Route 1 runs the original FP64 MACE-MP-0 calculator with standard ASE VelocityVerlet. Route 3 uses the LAMMPS ase54 pair and the independent 5+4 evaluator. Route 5 runs LAMMPS with the XL compact model, compiled message kernels, shared spline rows and the pair tally collector. All three request energy, forces and six configurational stress or pressure components on every step.

### Tesla V100-SXM2 (16 GB)

Each completed cell gives median **ms/step / peak MiB**. Each timing window restarted from the supplied state with 16 warmup and 64 timed steps at 0.5 fs. The median covers eight windows on a single allocated GPU. Memory is the highest observed compute-process allocation from startup through exit across these windows, sampled every 50 ms. Each trace was checked for other compute processes on the same GPU.

| Input | Model | Original MACE (1) | LAMMPS 5+4 (3) | LAMMPS 5+4 + XL (5) | 1/3 | 1/5 | 3/5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Water (5,184) | Small | OOM | 78.368 / 12,122 | 52.486 / 1,508 | — | — | 1.49× |
| Water (5,184) | Medium | OOM | OOM | 102.579 / 2,100 | — | — | — |
| SrTiO₃ (5,000) | Small | OOM | 66.065 / 10,410 | 38.938 / 1,654 | — | — | 1.70× |
| SrTiO₃ (5,000) | Medium | OOM | OOM | 80.189 / 2,232 | — | — | — |

The original MACE calculator exhausted GPU memory during the initial full-size calculation in all four conditions. Both Medium 5+4 runs passed the initial energy/force/stress check and exhausted GPU memory in the first MD process. Their failed-attempt memory readings appear separately in the summary CSV. Ratios use successful medians on the same card. The observed peak difference between routes 3 and 5 measures the entire implementation, including the evaluation kernels, work buffers and spline storage.

#### Numerical verification

The CPU reference uses the exact periodic repetition of the starting coordinates: the script checks species, positions and cell, evaluates original FP64 MACE on the 648-atom water or 625-atom oxide cell and maps its energy, force and stress to the full-size box. Both LAMMPS routes agree with this reference on the full initial geometry. The ideal initial SrTiO₃ lattice has near-zero forces.

Route 3 maximum absolute errors across the four initial states were 2.78e-13 eV/atom for energy, 3.37e-13 eV/Å for force and 1.57e-15 eV/Å³ for stress.

Route 5 maximum absolute errors across the four initial states were 6.77e-09 eV/atom for energy, 8.52e-08 eV/Å for force and 5.94e-10 eV/Å³ for stress.

[Per-route timing, memory and OOM stage](v100-summary.csv) · [Cross-route speedups](v100-speedups.csv) · [All geometry checks, timing windows and sampled peaks](v100-windows.csv).
