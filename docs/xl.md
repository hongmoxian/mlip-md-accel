# Run MACE Small or Medium with shared XL splines on V100

Build the native runtime once. Export each MACE-MP-0 checkpoint separately. ASE and LAMMPS share the R0/R1 modules for each export. Small uses the tuned scalar-source R1 kernel and Medium uses XL's generated scalar/vector-source R1 kernel. R0 compares the cubic coefficients bit for bit. R1 compares both knot values and distance derivatives. A layer keeps its dense rows when the tested rows differ.

OFF23 Medium (H/O) and OMAT-0 Medium (Sr/Ti/O) use the same build and export sequence. Use the matching checkpoint and element list for each job. The [V100 transfer benchmarks](../paper/benchmarks/mace-medium-transfer/README.md) report which spline rows could be shared.

## Build the CUDA runtime

From the project root, use a Linux Python 3.12 CUDA environment with a V100-compatible toolkit, compiler, CMake and BLAS. The reference run used CUDA 12.9.2, one MPI rank and one CPU thread.

```bash
python -m pip install -e '.[cuda12]' symmetrix-xl==0.2.0 symmetrix-xl-cuda12-sm70==0.2.0
mkdir -p build-native
xl="$PWD/build-native/xl"
lammps="$PWD/build-native/lammps"
runtime="$PWD/build-native/xl-rows-runtime"
git clone --branch v0.2.0 --recurse-submodules https://github.com/bonan-group/symmetrix-xl.git "$xl"
git clone --branch stable_30Sep2026_update1 --depth 1 https://github.com/lammps/lammps.git "$lammps"
for patch in paper-speed flat-edge-geometry xl-inner-observables xl-triclinic-geometry xl-spline-rows; do
  git -C "$xl" apply "$PWD/lammps/patches/$patch.patch"
done
bash lammps/build.sh "$xl" "$lammps" build-native/sm70 sm70
archive=$(find build-native/sm70/build -name liblammps.a -print -quit)
python lammps/build_xl_rows.py --build "$(dirname "$archive")" --xl-source "$xl" \
    --patched "$xl" --output "$runtime"
export PYTHONPATH="$runtime:${PYTHONPATH:-}"
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Export and run

Set `checkpoint` to the chosen weight file and `size` to `small` or `medium`. Include all elements in the intended simulation. By default, the builder prepares modules that support spline-row sharing. The explicit `--spline-rows` flag selects the same build. Supply a new module directory for each export and GPU architecture.

```bash
mkdir -p "models/$size"
compact="$PWD/models/$size/compact.json"
modules="$PWD/models/$size/modules"
symmetrix_extract_mace --model "$checkpoint" --chemical-symbols Cu Au O H \
    --num-spline-points 8192 --output "$compact"
python lammps/prepare.py --model "$compact" --out "$modules" --arch 70

conservative-md --framework mace --model "$compact" --xl-artifacts "$modules" \
    --structure initial.extxyz --ensemble npt --temperature-K 300 --pressure-GPa 0.0001 \
    --dt-fs 0.5 --steps 5000 --output npt.extxyz
python lammps/run.py --lmp "$runtime/lmp-rows" --model "$compact" --modules "$modules" \
    --case au-water --route C --ensemble npt --warmup 5 --steps 5000
```

Select `--ensemble nve` for fixed-cell runs. Under fully flexible NPT, ASE checks atomic displacement and lattice deformation against the last neighbor search. While the buffered list covers the cutoff, ASE sends the new cell and its inverse to XL. XL updates the periodic edge vectors, and ASE normalizes the virial with the current volume. A failed coverage check starts a new neighbor search. Both Small and Medium use this path with the same installed XL 0.2.0 runtime.

The [paired V100 timings and validation](../paper/benchmarks/mace-md-v100/README.md#ase-graph-reuse-in-fully-flexible-npt) cover both systems. For LAMMPS NPT, add `--reuse-changing-cell` to route C/D after building the triclinic geometry patch. For a custom input use `MLIP_LMP_FLAT_EDGE_REFRESH=1`, a triclinic box and `fix npt ... tri ...`. The pair style caches the full LAMMPS outer list in tilted or deforming cells and refreshes edge vectors from current ghost coordinates. A stationary orthogonal box retains the shorter inner list. Older builds use `MLIP_LMP_FLAT_EDGE_REFRESH=0` for NPT. The supplied script verifies the selected modules and reports complete-step time.

A line beginning with `XL_PACKED_ROWS` reports physical and logical row counts and the coefficient bytes saved. The runtime checks for exact row sharing at initialization by default. Set `MLIP_XL_SPLINE_ROWS=off` for one MD run to measure the same modules with dense tables. Older builds without shared-row support can use the [original Small example](../lammps/README.md) with `--no-spline-rows` at preparation. To reuse a previously qualified Small build, add `--base-modules /path/to/xl-kernels` when preparing the new directory.

## Optional Medium vector R1 schedule on V100

For an OFF23 Medium H/O or OMAT-0 Medium Sr/Ti/O compact export, prepare a
second module directory to try the FP64 edgewarp8 reverse kernel on sm_70.

```bash
python lammps/prepare.py --model "$compact" --out models/medium/edgewarp8-sm70 \
    --arch 70 --medium-edgewarp8
```

Pass this directory as `--modules` to the LAMMPS runner. Its
`spline-rows.json` records `r1_schedule` as `vector-edgewarp8`.
Omit the flag in a separate build to compare against the default XL-generated
Medium reverse kernel. The option checks the vector coupling program and layout
of the export. It works with the shared and dense spline readers.

In the fused R1 backward pass, a block stages the source atom's 128 scalar and
384 vector components once. Eight warps process that atom's incident edges,
with one warp per edge at a time. The generator keeps XL's per-path tensor
contractions, and the warps reduce their source-feature gradients before writing
them back.

The table reports FP64 NVE milliseconds per complete step on one node with
V100-SXM2 16 GB GPUs. These measurements used a separate fixed-cell MPI
domain-decomposition driver, one rank per GPU, a 0.5 fs timestep, a 1.0 Å
neighbor skin, and pair energy and all six configurational pressure components
at every step. Both columns used identical spline sharing, sampling, R0, M1 and
MPI settings. Each process warmed up for 16 steps and timed three 64-step
windows. The times are the median of the two independent process medians.

| System and checkpoint | GPUs | XL-generated R1 | Vector edgewarp8 R1 |
|---|---:|---:|---:|
| Water, 5,184 atoms, OFF23 Medium | 4 | 18.70 | 17.77 |
| Water, 5,184 atoms, OFF23 Medium | 8 | 14.80 | 14.03 |
| SrTiO₃, 5,000 atoms, OMAT-0 Medium | 4 | 25.13 | 23.67 |
| SrTiO₃, 5,000 atoms, OMAT-0 Medium | 8 | 18.94 | 18.07 |

[Individual timing windows](../paper/benchmarks/mace-medium-transfer/vector-edgewarp8-v100.csv)

## Medium R0 one-pass and R1 L2/register accumulation

For XL 0.2.0 compact exports with the Medium 128-scalar + 128-vector R1
contract, `--medium-onepass-l2-reg` builds dense spline modules in either
precision. R0 visits each receiver's neighbors once per 32-channel tile,
accumulating all four harmonic orders. R1 keeps the eight-warps-per-block
edge schedule, uses L2-cache loads for the receiver adjoints, and accumulates
the four source gradients per channel in registers before writing to shared
memory. Cutoffs, spline coefficients, neighbor skin and the MD timestep
are properties of the original model and input.

Build one bundle per compact export, precision and GPU architecture. The
FP32 runner uses XL's fixed-cell MPI speed path, even when launching one
rank. For this runtime, start with a separate clean XL v0.2.0 checkout
(`xl_mpi`), the LAMMPS revision used above (`lammps`), and GPU-aware MPI.
From the mlip-md-accel checkout:

```bash
arch=70   # V100; use 80 for A100
for patch in paper-speed flat-edge-geometry medium-fixed-mpi; do
    git -C "$xl_mpi" apply "$PWD/lammps/patches/$patch.patch"
done
python "$xl_mpi/tools/symmetrix_build.py" lammps --source "$lammps" \
    --prefix "$PWD/build-native/mpi-sm${arch}/install" --build-root "$PWD/build-native/mpi-sm${arch}/build" \
    --backend cuda --arch "sm${arch}" --host-cxx g++ --mpi on --mpi-cxx mpicxx \
    --require-gpu-aware-mpi --particle-mesh off
lmp="$PWD/build-native/mpi-sm${arch}/install/bin/lmp"
```

With `compact` pointing to the OMAT-0 Medium export, build into a new
directory. The runner verifies the model and cubin hashes and reads the
dtype from `medium-onepass.json`.

```bash
dtype=float32   # or float64
modules="models/omat0/onepass-sm${arch}-${dtype}"
python lammps/prepare.py --model "$compact" --out "$modules" --arch "$arch" \
    --medium-onepass-l2-reg --precision "$dtype"
python lammps/run.py --lmp "$lmp" --model "$compact" --modules "$modules" \
    --case sto5000 --ensemble nve --route C
```

Route C uses dense spline rows and the optimized R0 and R1 modules with
flat-edge refresh. Route A uses stock R0/R1 modules from the same build.
The FP64 single-rank path uses `symmetrix/mace/kk` and an explicit M1. The
FP32 path uses `symmetrix/mace/float32/kk`. The runner launches one rank.
For a multi-rank FP32 fixed, orthogonal, periodic cell, launch one MPI rank
per GPU using the MPI-enabled binary above. With `modules` set to the
absolute bundle directory as a LAMMPS variable, keep the existing MD input
and use:

```lammps
pair_style symmetrix/mace/float32/kk mpi_message_passing streamed_edges direct profile speed &
    jit_device_artifact "${modules}/r1-edgewarp8-l2-reg.cubin" jit_device_blocks_per_compute_unit 8 &
    jit_r0_device_artifact "${modules}/r0-onepass.cubin" jit_r0_device_blocks_per_compute_unit 3 &
    jit_r0_device_schedule receiver-edge16 paper_speed_m1 "${modules}/m1-upstream.cubin"
```

Set `MLIP_LMP_FLAT_EDGE_REFRESH=1` and `MLIP_XL_SPLINE_ROWS=off` for this dense
bundle. Check that every rank reports the intended R0, R1 and M1 and that
moving steps increase the coordinate refresh count. On an existing single-GPU
FP32 capacity installation with FP32 flat-edge support, the same R0/R1
modules can replace the original ones while retaining the existing chunk32
M0 (8 blocks/SM). This was the single-rank configuration for the A100 timing.

FP32 full-step medians for 5,000-atom SrTiO₃ with MACE-OMAT-0 Medium are
shown in ms/step. The V100 rows used a separate fixed-cell MPI driver,
a 1.0 Å neighbor skin, a 0.5 fs timestep, and six independently ordered
comparisons per GPU count. The A100 row used a single GPU, a 0.5 Å skin,
a 0.5 fs timestep and three independent timings per implementation.

| GPUs | Stock XL | Original combo + edgewarp8 | One-pass + edgewarp8 L2/register | JET |
|---|---:|---:|---:|---:|
| V100-SXM2 ×4 | 18.009 | 16.168 | 15.537 | — |
| V100-SXM2 ×8 | 12.999 | 15.717 | 15.294 | — |
| A100 ×1 | — | — | 14.252 | 15.261 |

The complete FP64 combination was checked on a single V100-SXM2 using
625-atom SrTiO₃ and the OMAT-0 Medium export. Both stock and optimized
modules advanced 11 NVE steps. Stock XL also recomputed the optimized
trajectory's final coordinates. Across the initial and common final geometry
the largest absolute force component difference was 3.6 × 10⁻¹⁴ eV/Å and
the largest configurational pressure component difference was 4.4 × 10⁻¹¹ bar.
The 5,000-atom speed comparisons above apply to FP32. FP64 speedups for
the combined changes and A100 FP64 runtime parity remain unmeasured.

## Collect energy and configurational pressure every LAMMPS step

Rebuild `lmp-rows` with the `build_xl_rows.py` command above to install `fix xl/pair/observables`. Existing compact exports and CUDA modules can be reused. With shared-row modules, `lammps/run.py` detects the fix in the executable and reports `"sampler": "pair"` in its output. An older executable uses the standard sampler. Set `--sampler standard` or `--sampler pair` to select the implementation for a comparison.

In a custom input, install the fix after defining the potential. It requests the pair energy and global virial on every step even when thermo output is infrequent. The seven vector entries contain the pair potential energy followed by the pair contribution to pressure in LAMMPS order (xx, yy, zz, xy, xz, yz). With `units metal`, these have units of eV and bar. Use the standard LAMMPS thermodynamic computes for a total that also includes kinetic, bonded, long-range, or other fix contributions.

```lammps
fix sample all xl/pair/observables
thermo_style custom step f_sample[1] f_sample[2] f_sample[3] f_sample[4] f_sample[5] f_sample[6] f_sample[7]
thermo_modify norm no
thermo 1000
run 5000
```

The fix uses LAMMPS's `pe pair` and `pressure NULL pair` computes. Its Kokkos data masks are empty because those two computes access global tallies. The compute IDs derived from the fix ID (`sample_pair_pe` and `sample_pair_pressure` in this example) belong to the fix until it is removed.

## Reproduce the original Small fixed-cell paper configuration

Use the MACE CUDA environment described in the README, a CUDA toolkit with SM70 support, and the MACE-MP-0 Small checkpoint. Run the following commands from the software checkout to prepare artifacts for the tested model and GPU. The export contains 8,192 radial spline knots. Set `checkpoint` to the original model file.

```bash
python -m pip install symmetrix-xl==0.2.0 symmetrix-xl-cuda12-sm70==0.2.0
symmetrix_extract_mace --model "$checkpoint" --chemical-symbols Cu Au O H \
  --num-spline-points 8192 --output compact.json
for stage in m0 m1 r0; do
  python -m mace_md_lab.xl_product --symmetrix-json compact.json \
    --artifact-dir xl-kernels --stage "$stage"
done
python -m mace_md_lab.xl_r0_algorithm --symmetrix-json compact.json \
  --artifact-dir xl-kernels --variants tilegrad
python -m mace_md_lab.xl_r1_algorithm --compact compact.json \
  --directory xl-kernels --variants edgewarp8
export SYMMETRIX_JIT_CACHE="$(mktemp -d /tmp/mlip-xl-XXXXXXXX)"
conservative-md --framework mace --model compact.json --xl-artifacts xl-kernels \
  --structure initial.extxyz --ensemble nve --dt-fs 0.5 --steps 8 --output xl.extxyz
```

The driver uses the Kokkos neighbor builder, XL's compact radial representation, and the adapted message kernels. Both compiled kernel families must match the compact export. The benchmark uses the upstream M0 operator explicitly for pure Cu. Table S3A times the kernels with the ASE integrator; Table S3B times the combined fixed-cell driver. The [benchmark guide](../paper/README.md) identifies the measurements used for each comparison.
## Unified Medium qualification before CUDA Graph replay

The `codex/unified-medium` implementation collects the Medium kernel changes
and the pre-745642 runtime changes behind independent controls. The
[unified Medium report](unified-medium.md) records the completed non-Graph
selection and the subsequent optional pair-force Graph layer.
It targets single-rank, orthogonal, fully periodic NVE. Existing FP64/NPT routes
remain separate until the final cross-case qualification.

The source base is Symmetrix-XL 0.2.0 at
`95b1f33aaa7c8c918723ca475033ddd41939adef`, LAMMPS at
`098ffdefa525cabc82272925de02e9884f58c657`, and this project's Medium generators.
Apply these project patches, in order, to a fresh XL checkout:

```bash
patch_dir="$PWD/lammps/patches"
for patch in paper-speed flat-edge-geometry xl-inner-observables xl-medium-local-fp32 xl-spline-rows; do
  git -C "$XL" apply "$patch_dir/$patch.patch"
done
bash lammps/build.sh "$XL" "$LAMMPS" "$BASE_OUTPUT" sm80
```

Use the configured directory containing `CMakeFiles/lmp.dir/link.txt` as
`BASE_BUILD`. On an allocated compute node, build the unified native overrides
and the independent module bundle:

```bash
python lammps/build_unified.py --build "$BASE_BUILD" --xl-source "$XL" \
  --lammps-source "$LAMMPS" --output "$NATIVE_OUTPUT"
python lammps/prepare.py --unified-medium --arch 80 --precision float32 \
  --model "$COMPACT" --out "$MODULE_OUTPUT"
```

The native builder verifies the base source hashes, rebuilds its own pair,
device-query, neighbor-preparation and sampler objects, then records the source,
object, original archive, compiler, link command and executable hashes in
`build.json`. The default build excludes Graph; `--graph` rebuilds its optional
capture layer from the same pinned sources. Generated CUDA
sources and cubins have per-artifact hashes in `unified.json`; the runner rejects
model or module mismatches. Both dense and shared-row runs use the exact same
row-aware cubins. Only `MLIP_XL_SPLINE_ROWS=off|auto` changes storage.

The module bundle separates R0's one-pass forward and receiver-adjoint backward,
R1's source-owned edgewarp8 schedule, its L2 loads and register accumulation,
R1's receiver-owned backward, and its forward multiplication order. The
receiver-owned R1 schedule uses shared receiver adjoints and atomic source
updates; L2 loads are not another independent option on that schedule.

Runtime controls default off in the qualification binary:

| Control | Effect | Scope |
|---|---|---|
| `MLIP_REUSE_EV=1` | Reuse seven energy/virial device and host slots | Flat inner-edge tally path |
| `MLIP_CACHE_DEVICE_PROPERTIES=1` | Cache device properties per host thread and CUDA device | CUDA environment queries |
| `MLIP_PARALLEL_GUARD=1` | Parallelize the pairwise displacement safety check | Fixed-cell inner-edge path |
| `MLIP_DEVICE_GRAPH=1` | Prepare neighbor indexing on the GPU | Local FP32 direct path with fixed-workspace mode disabled; this is **not CUDA Graph replay** |
| `MLIP_LMP_FLAT_EDGE_REFRESH=1` | Cached inner edges and flat coordinate refresh | Fixed periodic cell, inner skin 0.15 Å |

`ablate_unified.py` first evaluates every configuration on the same six frozen
frames. The validation-only `MLIP_AUDIT_RERUN_SYNC` path marks newly read host
coordinates before Kokkos atom migration; it runs only when reading snapshots,
outside timed MD steps. The
initial FP32 acceptance limits are maximum component force error 1e-4 eV/Å,
energy error 1e-7 eV/atom and configurational pressure error 0.03 bar against the
control. A failure prevents that experiment's throughput measurements.

```bash
python lammps/ablate_unified.py --lmp "$NATIVE_OUTPUT/lmp-unified" \
  --model "$COMPACT" --modules "$MODULE_OUTPUT" \
  --data paper/benchmarks/lammps/inputs/sto5000.data \
  --symbols 'Sr Ti O' --atoms 5000 --output "$RESULT_OUTPUT"
```

Each timing window uses a fresh process, 100 warmup steps and 300 measured
steps. Three rounds shuffle configuration order reproducibly. Complete-step
and Pair times, selected modules, neighbor rebuild counters and row savings
are preserved. Audit dumps and memory sampling are excluded from throughput
windows. `--only` restricts the matrix while retaining its control. A separate
`--spline-points` experiment changes only the radial grid; `--audit-reference`
can compare it against saved full-grid frames. Grid approximation must be
reported separately from exact-storage sharing and kernel scheduling.

For a screening run, `--windows-per-process 3 --rounds 1` reduces initialization
cost; these are three windows from one process, not three independent runs.
Add `--reset-between-windows` to restore both coordinates and velocities before
each warmup. Final comparisons should run serially without concurrent profiling
and report the spread as well as the median. `--qualification` reuses passed
numerical audits only when the binary, model, data, module bundle and complete
configuration match. `--resume` checks those inputs and the GPU before reusing
completed records.

`profile_unified.py` collects a separate Nsight Systems trace. Its memory metric
is the peak of live CUDA device/array/static allocations, excluding CUDA context
and driver overhead; it is not directly comparable with an NVML process-memory
peak. The trace also checks both runtime and driver API tables for Graph replay.
