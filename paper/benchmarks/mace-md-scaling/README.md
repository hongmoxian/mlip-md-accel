# MACE NVE on 5,184-atom water and 5,000-atom SrTiO₃

Route 1 runs the original FP64 MACE-MP-0 calculator with standard ASE VelocityVerlet. Route 3 uses the LAMMPS ase54 pair and the independent 5+4 evaluator. Route 5 runs LAMMPS with the XL compact model, compiled message kernels, shared spline rows and the pair tally collector. All three request energy, forces and six configurational stress or pressure components on every step.

## Tesla V100-SXM2 (16 GB)

Each completed cell gives median **ms/step / peak MiB**. Each timing window restarted from the supplied state with 16 warmup and 64 timed steps at 0.5 fs. The median covers eight windows on a single allocated GPU. Memory is the highest observed compute-process allocation from startup through exit across these windows, sampled every 50 ms. Each trace was checked for other compute processes on the same GPU.

| Input | Model | Original MACE (1) | LAMMPS 5+4 (3) | LAMMPS 5+4 + XL (5) | 1/3 | 1/5 | 3/5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Water (5,184) | Small | OOM | 78.368 / 12,122 | 52.486 / 1,508 | — | — | 1.49× |
| Water (5,184) | Medium | OOM | OOM | 102.579 / 2,100 | — | — | — |
| SrTiO₃ (5,000) | Small | OOM | 66.065 / 10,410 | 38.938 / 1,654 | — | — | 1.70× |
| SrTiO₃ (5,000) | Medium | OOM | OOM | 80.189 / 2,232 | — | — | — |

The original MACE calculator exhausted GPU memory during the initial full-size calculation in all four conditions. Both Medium 5+4 runs passed the initial energy/force/stress check and exhausted GPU memory in the first MD process. Their failed-attempt memory readings appear separately in the summary CSV. Ratios use successful medians on the same card. The observed peak difference between routes 3 and 5 measures the entire implementation, including the evaluation kernels, work buffers and spline storage.

### Numerical verification

The CPU reference uses the exact periodic repetition of the starting coordinates: the script checks species, positions and cell, evaluates original FP64 MACE on the 648-atom water or 625-atom oxide cell and maps its energy, force and stress to the full-size box. Both LAMMPS routes agree with this reference on the full initial geometry. The ideal initial SrTiO₃ lattice has near-zero forces.

Route 3 maximum absolute errors across the four initial states were 2.78e-13 eV/atom for energy, 3.37e-13 eV/Å for force and 1.57e-15 eV/Å³ for stress.

Route 5 maximum absolute errors across the four initial states were 6.77e-09 eV/atom for energy, 8.52e-08 eV/Å for force and 5.94e-10 eV/Å³ for stress.

[Per-route timing, memory and OOM stage](v100-summary.csv) · [Cross-route speedups](v100-speedups.csv) · [All geometry checks, timing windows and sampled peaks](v100-windows.csv).

## RTX 5090

The same four groups were submitted to the RTX 5090 partition. The production job is waiting for a single-GPU allocation.

## Reproduction

[Inputs, commands, memory sampling and restart instructions](reproduce.md). The V100 measurements used mace-torch 0.3.16, ASE 3.29.0, CUDA 12.9.2 for the native build, FP64 and the runtime from commit `20d2306`. LAMMPS reports total time over the 64-step loop. The ASE reference times the VelocityVerlet run with CUDA synchronization at both boundaries.
