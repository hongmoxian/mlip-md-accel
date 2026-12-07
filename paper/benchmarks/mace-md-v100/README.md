# MACE-MP-0 molecular dynamics on V100

Times cover one complete MD step on a single Tesla V100-SXM2 (16 GB) in FP64. Each window contains 5,000 timed steps of 0.5 fs (2.5 ps). The throughput ratio is the ASE time divided by the LAMMPS time. A value above one means LAMMPS completed more steps per second. The comparison uses the optimized ASE interface in the same table as its baseline.

[Speedups relative to original MACE](original-mace-reference.md) use the archived short-window reference for each available model, system and ensemble.

## Without XL

The independent 5+4 runtime reads the original checkpoint. ASE and the LAMMPS `ase54` pair select the message kernels from the model representation. Each entry is the median of two windows with 16 warmup steps each.

| Model | System | Ensemble | ASE (ms/step) | LAMMPS (ms/step) | LAMMPS / ASE throughput |
|---|---|---|---:|---:|---:|
| Small | Cu (108) | NVE | 2.474 | 2.394 | 1.033× |
| Small | Cu (108) | NPT | 4.722 | 2.419 | 1.952× |
| Small | Au/water (192) | NVE | 4.163 | 3.865 | 1.077× |
| Small | Au/water (192) | NPT | 6.974 | 3.666 | 1.902× |
| Medium | Cu (108) | NVE | 4.264 | 4.158 | 1.025× |
| Medium | Cu (108) | NPT | 6.591 | 4.186 | 1.575× |
| Medium | Au/water (192) | NVE | 7.518 | 7.005 | 1.073× |
| Medium | Au/water (192) | NPT | 10.253 | 6.553 | 1.565× |

[Individual timing windows](timings-no-xl.csv). The NPT ASE entries for both models were measured with the released moving-cell calculator. Fixed-cell entries and LAMMPS entries reuse the earlier matched V100 runs. The new ASE NPT and retained LAMMPS NPT windows used separate GPU allocations.

## With XL and spline-row sharing

Both interfaces use the same checkpoint-specific compact export, 8,192 spline knots, generated CUDA modules and shared radial rows. ASE entries use one window. LAMMPS entries are medians of two windows with the native pair tally collector. Each window starts from the common input and contains five warmup steps followed by 5,000 timed steps. The ASE and LAMMPS allocations were separate.

| Model | System | Ensemble | ASE (ms/step) | LAMMPS (ms/step) | LAMMPS / ASE throughput |
|---|---|---|---:|---:|---:|
| Small | Cu (108) | NVE | 2.222 | 1.790 | 1.242× |
| Small | Cu (108) | NPT | 4.485 | 2.177 | 2.060× |
| Small | Au/water (192) | NVE | 2.452 | 2.276 | 1.077× |
| Small | Au/water (192) | NPT | 4.098 | 2.359 | 1.737× |
| Medium | Cu (108) | NVE | 4.283 | 3.092 | 1.385× |
| Medium | Cu (108) | NPT | 5.356 | 3.387 | 1.582× |
| Medium | Au/water (192) | NVE | 4.539 | 4.310 | 1.053× |
| Medium | Au/water (192) | NPT | 6.845 | 4.718 | 1.451× |

[Individual timing windows](timings-xl.csv). The interface comparison includes each integrator and its geometry updates.

### LAMMPS collection of global pair tallies

Each row compares the original `fix ave/time` input to `fix xl/pair/observables` on the same V100 using the same executable and modules. Each block contains two 5,000-step windows per sampler. The order was reversed for the second pair of windows. Both samplers collect potential energy and all six configurational pressure components every step, alongside the forces used by the integrator. The pair supplies the full potential energy in these MACE-only inputs.

| Model | System | Ensemble | Standard (ms/step) | Pair collector (ms/step) | Speedup | Modify, standard → pair (ms/step) |
|---|---|---|---:|---:|---:|---:|
| Small | Cu (108) | NVE | 2.546 | 1.790 | 1.42× | 0.738 → 0.015 |
| Small | Cu (108) | NPT | 2.790 | 2.177 | 1.28× | 0.851 → 0.111 |
| Small | Au/water (192) | NVE | 3.239 | 2.276 | 1.42× | 0.735 → 0.011 |
| Small | Au/water (192) | NPT | 3.535 | 2.359 | 1.50× | 0.850 → 0.109 |
| Medium | Cu (108) | NVE | 4.165 | 3.092 | 1.35× | 0.726 → 0.011 |
| Medium | Cu (108) | NPT | 4.347 | 3.387 | 1.28× | 0.840 → 0.110 |
| Medium | Au/water (192) | NVE | 4.985 | 4.310 | 1.16× | 0.726 → 0.011 |
| Medium | Au/water (192) | NPT | 5.445 | 4.718 | 1.15× | 0.847 → 0.110 |

A separate control ran the **same collector** with all atom-array synchronization masks and with empty masks. For Medium NPT, the median Modify time fell from 0.870 to 0.108 ms/step on Cu and from 0.889 to 0.109 ms/step on Au/water. Each setting used two 1,024-step windows per system. LAMMPS reports these host-side phase timings; the complete loop time includes GPU execution and synchronization. [Matched windows and phase timings](lammps-xl-sampling.csv) · [Mask-only control](lammps-xl-masks.csv)

The integration test compares the seven sampled values against the standard LAMMPS thermodynamic computes every step, including after removing and recreating the fix. Energies, all atomic force components and configurational stresses on one 5,000-step endpoint per condition were also checked against the original FP64 MACE model on the same cell and coordinates. The largest absolute differences were 5.99 × 10⁻⁹ eV/atom in energy, 1.23 × 10⁻⁷ eV/Å in force and 3.05 × 10⁻¹⁰ eV/Å³ in stress. [Integration test](../../../tests/test_lammps_xl_observables.py) · [End-frame errors](lammps-xl-sampling-validation.csv) · [Usage](../../../docs/xl.md#collect-energy-and-configurational-pressure-every-lammps-step)

### ASE graph reuse in fully flexible NPT

Each row compares two ASE runs from the same starting coordinates and velocities on the same V100, with the same XL runtime, modules and shared spline rows. The only implementation change is the moving-cell geometry update. Both runs used five warmup steps followed by one continuous 5,000-step window. The old implementation rebuilt the graph 5,000 times in each timed window. With reuse, Cu retained the list built during warmup for the entire window.

| Model | System | Rebuild on cell change (ms/step) | Reuse (ms/step) | ASE speedup | Rebuilds with reuse |
|---|---|---:|---:|---:|---:|
| Small | Cu (108) | 11.629 | 4.485 | 2.59× | 0 |
| Small | Au/water (192) | 8.439 | 4.098 | 2.06× | 257 |
| Medium | Cu (108) | 12.829 | 5.356 | 2.40× | 0 |
| Medium | Au/water (192) | 10.763 | 6.845 | 1.57× | 260 |

[Paired timings, build counts and volumes](ase-xl-npt-reuse.csv). Coverage includes changes in atomic positions and the full cell matrix relative to the last neighbor search. Across the four 5,000-step end frames, the largest component errors relative to a fresh XL graph at the same geometry were 2.40 × 10⁻¹³ eV/Å for forces and 1.36 × 10⁻¹⁶ eV/Å³ for stress. The regression test compares energy, atomic forces and all six stress components with a freshly constructed XL graph on identical frames during shear, dilation, periodic wrapping and cumulative contraction. [Regression test](../../../tests/test_xl_moving_cell.py) · [Full-precision end-frame checks against fresh XL and MACE](ase-xl-npt-validation.csv)

### Peak GPU memory from spline-row sharing

Each entry shows the per-process peak with dense rows followed by the peak with shared rows, in MiB. Each pair used the same compiled modules and start state. The ASE NPT pairs use moving-cell graph reuse. The eight LAMMPS pairs were remeasured with the new pair tally collector. NVML sampled the process approximately every 10 ms from startup to exit in separate 16-step runs.

| Model | System | ASE NVE | ASE NPT | LAMMPS NVE | LAMMPS NPT | Saved (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Small | Cu | 782 → 782 | 782 → 782 | 784 → 784 | 786 → 786 | 0 |
| Small | Au/water | 2,536 → 1,128 | 2,536 → 1,128 | 2,540 → 1,132 | 2,540 → 1,132 | 1,408 |
| Medium | Cu | 1,306 → 1,306 | 1,306 → 1,306 | 1,308 → 1,308 | 1,308 → 1,308 | 0 |
| Medium | Au/water | 3,848 → 1,480 | 3,848 → 1,480 | 3,848 → 1,480 | 3,852 → 1,484 | 2,368 |

For Au/water, the two radial layers stored 3 of 9 and 1 of 6 logical rows. Cu already had one physical row in each layer. Across all 16 matched on/off final frames, maximum absolute differences were 4.55 × 10⁻¹³ eV in total energy, 1.10 × 10⁻¹² eV/Å in force and 4.74 × 10⁻¹⁵ eV/Å³ in configurational stress. The separate comparison of eight packed ASE frames against original MACE includes the XL spline approximation. [Dense and shared-row checks](xl-spline-checks.csv) · [XL versus original MACE](xl-vs-mace.csv)

## Run conditions and numerical verification

Each interface starts from the same [Cu](../../../lammps/examples/cu.data) or [Au/water](../lammps/inputs/au-water.data) file including velocities. Runs use one GPU, one rank, one CPU thread and fully periodic boundaries. Both paths evaluate energy, all atomic forces and six configurational stress components each step. Trajectory output and initial model loading are outside timed windows. Neighbor updates, graph recapture and MD integration during each window contribute to its elapsed time.

NVE holds the cell fixed. For NPT, ASE uses MTKNPT and LAMMPS uses `fix npt ... tri` at 300 K and 1 bar, with damping times of 50 and 500 fs. All six cell degrees of freedom can change. Each integrator evolves its own trajectory. Energy, force and stress checks use identical coordinates and cells for the optimized and reference calculations.

The independent ASE validation ran the installed `conservative-md` command for 5,000 steps for each model and system. It checked the serialized final structure against original FP64 MACE, then timed two independent 5,000-step windows via the same calculator and compared both full-precision final frames. For Medium, the largest force and stress differences over those full-precision frames were 5.33 × 10⁻¹⁵ eV/Å and 3.99 × 10⁻¹⁷ eV/Å³. Rereading the CLI's text-format output introduces coordinate and force rounding. The validation CSV records these comparisons separately.

| Medium CLI case | Initial volume (Å³) | Final volume (Å³) | Largest off-diagonal cell change (Å) |
|---|---:|---:|---:|
| Cu | 1,275.52 | 1,294.46 | 0.0260 |
| Au/water | 3,474.80 | 4,144.04 | 0.7266 |

[All ASE NPT validation frames](ase-npt-validation.csv). The benchmark environment used ASE 3.29.0, mace-torch 0.3.16, PyTorch 2.13.0+cu126, Triton 3.7.1, LAMMPS 30 Sep 2026 Update 1, and Symmetrix-XL 0.2.0 for XL runs.

## Reproduce the measurements

Install the [ASE runtime and a qualified checkpoint](../../../README.md#install-and-run). From the checkout root, run the public no-XL NPT validation with either checkpoint. Choose a fresh output directory for each run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python paper/benchmarks/mace-md-v100/ase_npt.py --model "$checkpoint" \
    --data lammps/examples/cu.data --out results/medium-cu
python paper/benchmarks/mace-md-v100/ase_npt.py --model "$checkpoint" \
    --data paper/benchmarks/lammps/inputs/au-water.data --out results/medium-au-water
```

The [independent LAMMPS instructions](../../../lammps/native_mace_gpu/ase54/README.md) give the build command, sampling and integration settings. To run with XL, [build the shared runtime and export the matching modules](../../../docs/xl.md), then use either interface from the checkout root. Set `--ensemble` to `nve` or `npt`.

```bash
python paper/benchmarks/mace-md-v100/ase_xl.py --model "$compact" --modules "$modules" \
    --data lammps/examples/cu.data --ensemble nve
python lammps/run.py --lmp "$runtime/lmp-rows" --model "$compact" --modules "$modules" \
    --case cu --route C --ensemble nve --warmup 5 --steps 5000
```

For a paired LAMMPS timing, use the same executable, compact export, modules and GPU allocation. Run the command above in the order `--sampler standard`, `--sampler pair`, `--sampler pair`, `--sampler standard`. Reverse the sampler order in alternate blocks. The [per-step native test](../../../tests/test_lammps_xl_observables.py) accepts the executable, compact model and module directory through `MACE_XL_LMP`, `MACE_XL_COMPACT` and `MACE_XL_MODULES`.
