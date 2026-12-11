# mlip-md-accel

GPU message kernels and neighbor-list reuse for molecular dynamics with pretrained interatomic potentials. Run MACE through LAMMPS or ASE to calculate energy, atomic forces and all six configurational stress components. The ASE driver also supports SevenNet-0 and DPA4-Mini-OMat24.

## Choose a MACE runtime

| Runtime | Model input | LAMMPS | ASE |
|---|---|---|---|
| 5+4 | Original MACE `.model` checkpoint | [`pair_style ase54`](lammps/native_mace_gpu/ase54/README.md) | `conservative-md --framework mace --model "$checkpoint"` |
| 5+4 + Symmetrix-XL 0.2.0 | Compact JSON and CUDA modules prepared for the checkpoint and target GPU | [`pair_style symmetrix/mace/kk`](docs/xl.md) | `conservative-md --framework mace --model "$compact" --xl-artifacts "$modules"` |
| Unified Medium development runtime | Compact JSON, unified modules and selected preset | [`unified.py`](docs/unified-medium.md#project-entry-point) | — |

The 5+4 runtime selects kernels from the checkpoint's interaction layers and feature layout. MACE-MP-0 Small uses scalar second-layer messages. MACE-MP-0 Medium, MACE-OFF23 Medium and MACE-OMAT-0 Medium share the vector-message implementation. The radial calculation follows each checkpoint, including the eight Bessel functions in OFF23 and the element-pair distance transform in OMAT. OMAT also retains its density normalization and short-range repulsion.

## Unified Medium project

The `codex/unified-medium` development combines the selected R0/R1 kernels,
exact XL row sharing, GPU neighbor preparation, parallel displacement checks
and optional CUDA Graph replay. One native binary supports replay disabled,
pair-force replay, and the restricted NVE integration extension. The current
preset covers OFF23 water5184 and OMAT sto5000 on one A100 in FP32.

Use `python lammps/unified.py build`, `prepare`, and `run` as the project entry
points. After preparing the pinned XL/LAMMPS base described in the
[build guide](docs/xl.md#unified-medium-qualification-before-cuda-graph-replay), the workflow is:

```bash
python lammps/unified.py build --build "$BASE_BUILD" --xl-source "$XL" \
  --lammps-source "$LAMMPS" --output "$NATIVE_OUTPUT"
python lammps/unified.py prepare --model "$COMPACT" --out "$MODULE_OUTPUT" \
  --arch 80 --precision float32
python lammps/unified.py run --lmp "$NATIVE_OUTPUT/lmp-unified" \
  --model "$COMPACT" --modules "$MODULE_OUTPUT" --case sto5000 \
  --replay off --output "$RUN_OUTPUT"
```

Choose `--replay off|pair|md` without changing the binary or module bundle.
The default is `off`; the default preset fixes the selected kernel/runtime
configuration. Build and run output directories must be new. The
[module decisions, measurements and scope](docs/unified-medium.md) describe
what is included in this development version.

The separate 4,096-node comparisons use matched checkpoints and FP32 on one
A100. Five independent runs give [1.3070x for OMAT sto5000](docs/unified-medium.md#point-matched-jet-qualification-job-745908)
and [1.0851x for OFF23 water5184](docs/unified-medium.md#off23-follow-up-job-746035).
The latest OFF23 follow-up retains direct A1 maps, cached reciprocal edge
indices and H2 GEMM, with Pair Graph replay. The 1.2x target is met for OMAT
only. The reports give the explicit experimental preset, build and preparation
commands; the original 8,192-node preset remains the default.

The optional [cross-topology Pair Graph experiment](docs/unified-medium.md#cross-topology-pair-graph-job-746057)
reduces captures from 146 to 1 in a 100+1,000-step water run. Its median is
8.89024 ms/step versus 8.97303 for the previous Pair Graph,
but one paired run regresses and the predeclared consistency rule is not met.
The capacity/replay path remains opt-in; the selected preset stays unchanged.

## Run the OFF23 water example in LAMMPS

From the repository root, use the [V100 XL build guide](docs/xl.md#build-the-cuda-runtime) to build `lmp-rows` once. Set `checkpoint` to the downloaded [MACE-OFF23 Medium weights](https://github.com/ACEsuit/mace-off/tree/main/mace_off23). Prepare the H/O export and its GPU modules once, then run the supplied 24-atom water cell.

```bash
compact="$PWD/off23-water.json"
modules="$PWD/off23-water-sm70"
symmetrix_extract_mace --model "$checkpoint" --chemical-symbols H O \
    --num-spline-points 8192 --output "$compact"
python lammps/prepare.py --model "$compact" --out "$modules" --arch 70
python lammps/run.py --lmp build-native/xl-rows-runtime/lmp-rows \
    --model "$compact" --modules "$modules" --case water24 \
    --ensemble nve --sampler pair --warmup 16 --steps 64
```

The last command prints a JSON record with milliseconds per complete MD step and the neighbor-list rebuild count. For fully flexible NPT, replace `--ensemble nve` with `--ensemble npt --reuse-changing-cell`.

**Spline-row sharing is enabled by default.** During initialization, XL checks the tables and stores a shared row when the required entries match exactly. To run the same modules with dense tables, prefix the MD command with `MLIP_XL_SPLINE_ROWS=off`. The explicit build flag `--spline-rows` remains valid. The [original Small benchmark](lammps/README.md) uses `--no-spline-rows` to build its legacy modules.

## Measured performance

The OFF23 and OMAT benchmarks use one V100, one MPI rank and FP64. Each speedup divides the official MACE ML-IAP + LAMMPS median step time by the optimized LAMMPS median. Peak GPU memory compares the same XL modules with sharing disabled and enabled.

| Model and input | 5+4 speedup (NVE / NPT) | 5+4 + XL speedup (NVE / NPT) | XL peak memory, dense → default (MiB) |
|---|---:|---:|---:|
| MACE-OFF23 Medium · 24-atom water | 10.28× / 10.66× | 11.62× / 10.70× | 2,172 → 1,532 |
| MACE-OMAT-0 Medium · 40-atom SrTiO₃ | 7.00× / 6.95× | 9.60× / 9.59× | 3,828 → 3,828 |

OFF23 water shared one second-layer row across three element pairs. OMAT retained all six second-layer rows for Sr/Ti/O. The OFF23 NPT timing windows overlapped for the two optimized runtimes. [Timings, memory, accuracy and raw windows](paper/benchmarks/mace-medium-transfer/README.md)

MACE-MP-0 Small and Medium were tested with both ASE and LAMMPS on Cu and Au/water in fixed-cell NVE and fully flexible NPT. The larger LAMMPS NVE benchmark compares official ML-IAP, 5+4, upstream XL and 5+4 + XL on 5,184-atom water and 5,000-atom SrTiO₃. [V100 interface comparison](paper/benchmarks/mace-md-v100/README.md) · [V100 and RTX 5090 large-system timings, memory and OOM results](paper/benchmarks/mace-md-scaling/README.md)

## Reproduce the paper

The [paper-v1.0 release](https://github.com/hongmoxian/mlip-md-accel/releases/tag/paper-v1.0) contains the code, benchmark measurements and all 13 liquid Cu trajectories for *Message Kernels and Neighbor List Reuse for Faster Conservative Molecular Dynamics* by Zhihong Wu and Jin-Cheng Liu. Download **Source code (zip)** on the release page and extract it. Run the commands below from the extracted directory with Python 3.10 or later. Both analyses run on a CPU using the archived measurements and coordinates.

| Result | Command | Output |
|---|---|---|
| Table 1, complete-step timings and speedups | `python paper/analysis/reproduce.py --out results` | `results/Table-1.csv` |
| Table S6, liquid Cu diffusion coefficients from coordinates | `python paper/analysis/reproduce.py --out results --trajectories paper/trajectories` | `results/Table-S6.csv` |
| Figures 2–4 and S3 | After generating Table S6, run `python paper/analysis/plot.py results` | PDFs in `results/` |

Table 1 uses only the Python standard library. For diffusion analysis and figure generation, install the additional dependencies with `python -m pip install numpy matplotlib`. The [benchmark guide](paper/README.md) maps each result to its input files, and the [trajectory guide](paper/trajectories/README.md) describes the liquid Cu runs.

## Native LAMMPS

[Reproduce the original Small LAMMPS build and Cu example](lammps/README.md). [Compare the V100 and RTX 5090 measurements](paper/benchmarks/lammps/README.md) or recalculate the speedups with `python paper/benchmarks/lammps/summarize.py`.

## Install and run

Use a Linux CUDA environment and the [upstream checkpoint](docs/checkpoints.md) for your chosen model. The V100 benchmarks used ASE 3.29.0 and one CPU thread. MACE and SevenNet used PyTorch 2.13.0, and DPA4 used PyTorch 2.12.0 with the DeePMD PyTorch CUDA backend. Use a separate environment for each framework to preserve the compatible e3nn and CUDA dependencies.

| Potential | Install from the software checkout |
|---|---|
| MACE | `python -m pip install -e '.[cuda12]'` |
| SevenNet | `python -m pip install -e '.[sevennet]'` |
| DPA4 | `python -m pip install -e '.[dpa4]'` |

Set `checkpoint` to the downloaded model path. The ASE driver reads a fully periodic structure with positions, cell and momenta. It writes the final structure with momenta, energy (eV), forces (eV/Å) and stress (eV/Å³). Generate a starting structure once and use it for either ensemble.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/make_interface.py --seed 109 --output initial.extxyz
conservative-md --framework sevennet --model "$checkpoint" --structure initial.extxyz \
  --ensemble nve --dt-fs 0.5 --steps 8 --output nve.extxyz
conservative-md --framework sevennet --model "$checkpoint" --structure initial.extxyz \
  --ensemble npt --temperature-K 300 --pressure-GPa 0.0001 --dt-fs 0.5 --steps 8 --output npt.extxyz
```

Select `mace` or `dpa4` with its own checkpoint to use the same commands. NVE uses the array-based velocity Verlet driver. Fully flexible NPT uses ASE MTK with damping times of 50 fs for the thermostat and 500 fs for the barostat. SevenNet groups the first projection and its transpose, shares later tensor-product derivatives and evaluates five radial networks and their slopes together. DPA4 uses edge-wise forward projections, a receiver-wise transpose, shared SO(2) derivatives and joint radial evaluation. For the MACE and SevenNet moving-cell evaluators the neighbor list can be reused while it covers the current cutoff. DeepPot updates its list for each geometry.

For MACE, supply the original checkpoint with `--model`. The moving-cell calculator selects the same kernels as fixed-cell NVE and divides the configurational virial by the current volume.

```bash
conservative-md --framework mace --model "$checkpoint" --structure initial.extxyz \
  --ensemble npt --temperature-K 300 --pressure-GPa 0.0001 --dt-fs 0.5 --steps 5000 --output npt.extxyz
```

Use `--ensemble nve` for a fixed cell. To use XL, follow the [build and export instructions](docs/xl.md), pass the compact JSON to `--model`, and add the matching `--xl-artifacts` directory.

The array driver and numerical checks support single-frame, fully periodic, unconstrained simulations with the published checkpoints. ASE stress components are ordered xx, yy, zz, yz, xz, xy and are positive in tension. Run `python -m pytest tests` in an installed model environment.
