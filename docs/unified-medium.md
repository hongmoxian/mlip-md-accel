# Unified Medium runtime and ablation

This implementation combines the Medium message kernels, exact spline-row
sharing, local neighbor preparation and runtime changes in one reproducible
build. The current qualification scope is one A100, one MPI rank, FP32,
fixed orthogonal periodic cells and NVE with a 0.5 fs timestep. The tested
models are MACE-OFF23 Medium (5,184-atom water) and MACE-OMAT-0 Medium
(5,000-atom SrTiO3). The initial qualification uses the original 8,192-point
radial tables; the later JET comparisons use matched 4,096-point exports.
FP64, NPT, changing cells and distributed runs are not qualified by these
experiments. Their existing project routes remain separate.

The experimental 4,096-point comparison against JET is documented in
[cross-topology Graph experiment](#cross-topology-pair-graph-job-746057),
[OFF23 kernel follow-up](#off23-follow-up-job-746035), and the preceding
[OMAT qualification](#point-matched-jet-qualification-job-745908).
It uses a separate, explicit preset. The 8,192-point extension and measurements are in
[NVE MD Graph extension](#fixed-grid-nve-md-graph-extension). It passes the
recorded implementation checks, but adding force clearing and integration
to Pair Graph has no established extra speed benefit in these tests. The
original 8,192-point preset remains unchanged; both Graph modes are optional.

## Cross-topology Pair Graph (job 746057)

The fixed-capacity implementation successfully reuses one CUDA Graph across
neighbor-topology rebuilds. The candidate does **not** pass the predeclared retention rule. It remains an experimental opt-in feature; the selected performance preset is not changed.
The median whole-step reduction relative to the previous Pair Graph is
0.923% (0.08279 ms/step).
The resulting median JET/candidate throughput ratio is **1.0928x**;
the 1.2x target remains unmet.

This test uses the job-746035 kernel recipe, unchanged 4,096-point OFF23 Medium
weights, water5184, FP32 with TF32 disabled, one MPI rank and the same
A100-SXM-64GB on gn4. The allocation requested one GPU for ten hours.
The saved checkpoint proof verifies the same learned parameters and 4,096
radial points in both JET layers. JET captures and replays its model Graph;
the existing torch.compile compatibility fallback is recorded separately.

Each configuration has five fresh processes, each with 100 warmup and
1,000 measured NVE steps at 0.5 fs, including potential energy and six
configurational pressures every step. Processes run serially in rotated,
reversed order in the same GPU allocation. These are medians of per-process
mean complete-step times. Profiling is a separate workload.

| Configuration | Median ms/step | All five process means, ms/step |
|---|---:|---|
| A: previous allocation and recapture rules, Pair Graph | 8.97303 | 8.96151, 9.06966, 8.95826, 8.97345, 8.97303 |
| B: reserve capacity, previous recapture rules, Pair Graph | 8.97660 | 8.97149, 8.96949, 8.97679, 8.98202, 8.97660 |
| C: fixed capacity and device active bounds, Graph off | 9.09319 | 9.05901, 9.09319, 9.05349, 9.10484, 9.09572 |
| D: fixed capacity and cross-topology Pair Graph | 8.89024 | 8.87274, 9.24110, 8.89790, 8.88759, 8.89024 |
| Previous allocation, Graph off | 9.08725 | 9.09542, 9.05399, 9.06290, 9.08725, 9.09339 |
| Reserve capacity, Graph off | 9.07009 | 9.06174, 9.08662, 9.07449, 9.06692, 9.07009 |
| JET model Graph replay | 9.71564 | 9.70337, 9.72137, 9.71564, 9.71308, 9.71665 |

Retention required at least a 0.3% reduction in the median and a positive
paired improvement in every repetition, recorded before timing.
The five A-to-D paired improvements are +0.991%, -1.890%, +0.674%, +0.957%, +0.923%. All observations are
retained, including the slower D sample. The slower sample still records
one capture, 1,099 subsequent replays and 146 topology builds; its extra
time falls in Pair. No cause has been established for that fluctuation.

Capacity reservation alone changes A minus B by
-0.00357 ms/step. With Graph disabled,
the fixed-active-bound change C minus B_off is
0.02310 ms/step.
C minus D is 0.20295 ms/step.
These conditional differences are not additive. The current JET median
would require 8.09637 ms/step for 1.2x,
or a further 8.93% time reduction.

### Storage and replay contract

The new layer reserves edge-index, geometry, model-topology, harmonic and
force-result storage with 25% headroom. Within that capacity, model extents
and addresses stay fixed. Device metadata supplies the current valid edge
count to geometry and harmonic kernels; R0/R1 and force scatter follow the
current device CSR degrees and offsets. Valid CSR edges still include the
existing neighbor skin, and the usual physical cutoff checks remain active.
Topology preparation and cached half-edge construction run outside replay.
No CUDA-module ABI, interpolation grid, weights or precision changes are used.

Topology generations continue to advance. Reuse additionally checks pointers,
node counts, H2 species-run layout and the fixed-cell execution scope.
Capacity growth discards the executable before replacing storage and performs
an uncaptured force evaluation before capture. Species-layout changes trigger
recapture. Model evaluation-generation/completion state is updated on replay.
The tested path is the local FP32 cached-half-edge Pair route; capacity mode
is not combined with the NVE integration Graph extension.

### Numerical and allocation checks

The full audit checks 99 actual replay frames within
capacity and 97 replay frames with forced capacity
growth (margin 1.0). It covers edge-count increases/decreases,
11 physical atom-order hashes and
155 periodic crossing components.
Illegal unused-tail indices are enabled during these tests.
Nine fixed-coordinate snapshots changing one atom's species exercise two
H2 layout invalidations. All force, energy and pressure comparisons pass.

The worst OFF23 discrepancies across these checks and the final binary's
fresh replay check are 6.99699e-07 eV/Angstrom in a force
component, 1.41836e-09 eV/atom in energy, and
0.000485634 bar in a pressure component. The limits are
1e-4 eV/Angstrom, 1e-7 eV/atom and 0.03 bar. The audit reader now rejects
non-finite values explicitly; all three audit unit tests pass.
This is an implementation-equivalence check at fixed coordinates.

The final binary differs from the full-audit binary only by removal of a
redundant per-step module-file scan and correction of one host diagnostic
counter. The exact source delta is checked, and the other 11 native objects
are reused with verified hashes. The final binary additionally passes a
fresh 100-step replay trajectory, frozen-frame comparisons, the public CLI,
and a six-frame OMAT compatibility check. OMAT's selected recipe is unchanged;
no new OMAT performance claim is made.

Separate Nsight traces measure peak live device/array/static CUDA allocations:
A 778.659 MiB, B 793.315 MiB,
C 793.315 MiB and D 793.315 MiB.
This excludes driver/context overhead and host/managed storage. Both A and D
retain XL row sharing; the capacity reservation adds 14.655 MiB
in this metric. The trace's CUDA API and kernel records are preserved.
There are still nine device allocations in the 19 intervals between the
first and last measured R0 launches in each configuration. The captured
storage is stable, but the surrounding execution is not allocation-free.
An initial unbounded count also included postrun activity; its corrected
window and original report are both preserved, with no GPU rerun.

An earlier five-round prototype passed numerical checks but was slower because
its hot-path scope guard reopened and scanned the CUDA module every step.
The existing initialization guard already performs that validation; the repeated
scan was removed and the complete primary timing batch repeated. The rejected
batch is retained in `final-v3/`. Two audit-driver failures (interleaved logs
and resetting a timestep with an active dump) and a profiling-parser failure
are also retained; their corrected checks use fresh output directories.

### Reproduce the optional capacity path

Build with `unified.py build --experimental-fixed-grid --experimental-off-next
--experimental-graph-capacity`, together with the pinned base/source/output
arguments from the existing build guide. The ordinary preset is reused;
capacity and topology replay are explicit runtime switches:

```bash
r=/home/wuzhihong/mlip-unified-dec10
g="$r/graph-reuse-20261211"
source "$g/env.sh"
python "$g/repo-public/lammps/unified.py" run \
  --lmp "$g/native-release/lmp-unified" \
  --model "$r/matched4096-745908/off/off-4096.json" \
  --modules "$g/release/modules" \
  --preset "$g/repo-public/lammps/presets/experimental-fixed4096-a100-fp32.json" \
  --case water5184 --replay pair --graph-capacity dynamic --topology-replay \
  --capacity-margin 1.25 --warmup 100 --steps 1000 \
  --output "$g/reproduction-new-directory"
```

Use `--graph-capacity reserve` without `--topology-replay` for B, and
`--replay off --graph-capacity dynamic` for C. The default capacity mode is
`off`. An older binary is rejected when capacity mode is requested.
The local evidence root is
`/home/ljcgroup/wuzhihong/mlip-unified-evidence/graph-reuse-20261211`.
`results.json` contains all observations and scope checks; `final-release/`
contains the primary raw timing records and `profiles-release/` the separate
traces. `release/manifest.json` records the source, binary, module and evidence
hashes. The native binary SHA256 is
`c5f6fce270e02cf5f2d17575f6ebbbac59edc907446a884fca10b434aca3b719`.

## OFF23 follow-up (job 746035)

The selected job-746035 OFF23 kernel recipe reaches **1.0851x JET throughput**. The requested
1.2x target is **not met**. It reduces median whole-step time by
9.15% relative to the preceding OFF23 preset in this same allocation.
The comparison keeps the original OFF23 Medium checkpoint, 5,184 water atoms,
4,096 spline nodes, one MPI rank, FP32 with TF32 disabled, a 0.5 fs NVE step,
and potential energy plus six configurational pressures every step. Both
codes use one A100-SXM-64GB on gn4, UUID
`GPU-8e80d9d7-5c95-2602-7372-cdeb499b9fac`.

Five independent processes per configuration alternated serially, each with
100 warmup and 1,000 measured steps. The metric is the median of five
per-process mean step times, not a median of individually timestamped steps.
No profiler or monitoring loop ran inside these primary timing windows.

| Configuration | Median ms/step | Range of five process means, ms/step |
|---|---:|---:|
| Previous 4,096-node OFF23 preset, Pair Graph on | 9.87063 | 9.86941–9.87574 |
| Retained follow-up, Graph off | 9.09430 | 9.05927–9.09811 |
| Retained follow-up, Pair Graph on | 8.96698 | 8.95953–8.97109 |
| JET, model Graph replay on | 9.73018 | 9.71305–9.73478 |

Pair Graph changes the retained candidate's median by
0.12732 ms/step. The paired JET/candidate ratios span
1.0827–1.0858; all five observations are retained.
At the measured JET time, the 1.2x target requires 8.10848 ms/step.
That requires another 9.57% reduction from this candidate.
JET's log confirms model capture and replay; its torch.compile compatibility
fallback remains recorded. That fallback does not disable model Graph replay.

The existing 5+4/XL kernels, exact spline-row sharing, GPU topology work,
ordering, H1 GEMM and R0 harmonic-basis derivative recipe remain the base.
The new selected additions are controlled by the same experimental preset.
The conditional ablation used three independent processes per option, with
100 warmup and 300 timed steps. Removing each option was compared with the
complete five-option combination. Retention required a positive paired
benefit in all three repetitions and a median benefit above 0.3% of the full
combination's time. The rule was recorded before those timing results.

| Addition | Median time saved in the full combination, ms/step | Decision |
|---|---:|---|
| A1 maps directly on strided tensors | 0.45340 | Retain |
| Topology-cached reciprocal half-edge indices | 0.09857 | Retain |
| Sum angular derivatives across channels | 0.00983 | Disable |
| Warp-cooperative first readout | 0.00447 | Disable |
| H2 grouped GEMM | 0.21080 | Retain |

These conditional differences are not additive. The pruned combination was
independently re-audited and remeasured in the primary trial above. One
no-A1 ablation process took 50.71833 ms/step; the two other no-A1 processes
were normal. The median rule retains that observation without treating its
large delay as a typical A1 benefit. An auxiliary monitored five-process
batch is preserved separately in `final/`; intermittent stalls were seen
with and without monitoring, and their cause has not been established.
`confirmation-protocol.json` identifies the full unmonitored repeat as the
primary batch, rather than removing individual observations.

Balanced ownership, cooperative forward reads, feature/radial prefetch,
channel splitting across warps, further register caching, R1 basis-derived
Cartesian gradients, smaller forward blocks and persisting L2 windows did
not establish a retained whole-step benefit. Early readout/H2 prototypes
failed compilation or scope checks. The first channel-split prototype failed
the force/pressure audit because multiple warps wrote the same edge force;
its atomic-write correction passed the audit but was slower. Failed and
unmeasured prototypes remain in the evidence and are not accepted versions.

The A1 path removes packing/unpacking around the same FP32 channel maps.
H2 uses grouped GEMM, preserving the existing FP64 affine reverse accumulation.
The half-edge list is rebuilt on topology changes, retains cutoff tests on
every force evaluation, and requires a matching CUDA module marker. Its
mismatched-module guards were exercised in both directions. Angular
accumulation and the readout experiment are disabled in the selected recipe.

Actual replay was audited on six saved frames spanning topology generations
with forced atom sorting and outer-neighbor rebuilding every ten steps.
Against the original 4,096-node implementation, maximum discrepancies were
1.03e-06 eV/Angstrom in a force component,
3.42e-09 eV/atom in energy and
0.00105642 bar in a configurational pressure component.
Against the selected candidate with Graph disabled, the maxima were
5.44e-07, 6.94e-10 and
0.000352575 in the same units. All pass the existing limits
of 1e-4, 1e-7 and 0.03. This is implementation equivalence on the tested
fixed-cell NVE scope; it is not a long-time physical validation.

The public native builder regenerated all eleven measured sources exactly
and reused their checksum-verified objects. Public module preparation
recompiled the retained CUDA sources. The executable and four selected
CUDA module binaries were byte-identical to the measured versions, and the
public OFF23 entry passed a GPU smoke run. The same binary passed OMAT's
saved-frame audit and public-entry smoke run with its new options disabled;
OMAT's historical five-process performance result is not remeasured here.
The original 8,192-node preset remains separate.

`XL_FRONTEND` is the pinned Symmetrix-XL 0.2.0 Python installation directory,
including its package metadata. The recorded cluster directory is
`/home/wuzhihong/mlip-unified-dec10/frontend`.

```bash
export PYTHONPATH="$XL_FRONTEND:$PYTHONPATH"
python lammps/unified.py build --build "$XL_BUILD" --xl-source "$XL_SOURCE" \
  --lammps-source "$LAMMPS_SOURCE" --output "$NATIVE" \
  --experimental-fixed-grid --experimental-off-next
python lammps/unified.py prepare-fixed-grid --model "$OFF_COMPACT4096" \
  --base-modules "$OFF_BASE_MODULES4096" --output "$OFF_CANDIDATE_MODULES" \
  --r1-blocks 64 --r0-lower-gradients --off-next
python lammps/unified.py run --lmp "$NATIVE/lmp-unified" \
  --model "$OFF_COMPACT4096" --modules "$OFF_CANDIDATE_MODULES" \
  --preset lammps/presets/experimental-fixed4096-a100-fp32.json \
  --case water5184 --replay pair --warmup 100 --steps 1000 --output "$OFF_OUTPUT"
```

Evidence: `mlip-unified-evidence/off-next-20261211/`, especially
`final-unmonitored/{experiment,summary,acceptance,audit}.json`,
`joint-ablation/`, `final-selection.json`, `selection-rule.json`,
`half-guards/`, and `release/checks/`. The complete monitored confirmation,
telemetry, rejected candidate sources and raw logs are retained. The first
half-edge build's self-hash timing issue is documented in
`half-builder-provenance-note.json`; subsequent builds use frozen source
directories and the public build independently verifies its native units.
The initial public preparation attempts lacked the Symmetrix Python package
and its distribution metadata. The resumed command explicitly sets the
existing pinned Python installation path, as shown above.

## Point-matched JET qualification (job 745908)

The OFF23 values in this historical section are superseded by the follow-up
above. The OMAT recipe and performance evidence remain unchanged.

The locked OMAT-0 Medium / 5,000-atom SrTiO3 candidate meets the requested
1.2x whole-step throughput target. On the same allocated A100-SXM-64GB,
five independently started processes per configuration alternated serially.
Each process used 100 warmup steps and 1,000 measured NVE steps, FP32 with
TF32 disabled, one MPI rank, a 0.5 fs timestep, and potential energy plus all
six configurational pressure components requested every step. Profiling was
excluded from these timing windows.
Each reported time is the median of five per-process mean step times
(LAMMPS Loop time divided by 1,000), not a median of individually timestamped
steps. The five runs repeat the same initial state.

| OMAT configuration | Median whole-step time (ms) |
|---|---:|
| Original unified 4,096-point configuration, Pair Graph on | 15.3919 |
| New candidate, Pair Graph off | 11.0122 |
| New candidate, Pair Graph on | 10.9524 |
| JET, model Graph replay on | 14.3151 |

The measured speedup is 14.3151 / 10.9524 = **1.3070x**. All five paired
ratios are between 1.3047 and 1.3098. Replay alone reduces the candidate's
median by 0.0598 ms/step; the main improvement comes from the kernels and
ordering. Whole-step timing includes integration and neighbor work. The
selected replay scope is pair-force computation, not full Verlet capture.

The candidate retains the previously selected single-pass R0, receiver-owned
backward kernels, exact XL row sharing, GPU neighbor construction and runtime
caches. It adds vector loads of an exactly permuted four-coefficient radial
layout, a reciprocal-edge R1 backward that combines both directed derivatives,
R1 grid scheduling at 64 blocks per compute unit, species/Morton ordering of
internal nodes, and species/radius ordering of complete edge records.
The scheduling parameter limits the launch grid; it does not request 64
simultaneously resident thread blocks on each SM. Node and edge permutations
preserve the input file, atom IDs, physical cutoff and neighbor membership.
Their combined benefit is measured; the spatial ordering's independent effect
under every edge ordering has not been established.

Actual replay was checked on six saved frames spanning topology generations,
with forced outer-neighbor rebuilding and atom sorting every ten steps. The
audit observed eleven distinct physical atom permutations. Against the original
4,096-point implementation, maximum discrepancies were 4.59e-6 eV/Angstrom in
a force component, 8.77e-9 eV/atom in potential energy and 0.00424 bar in a
configurational pressure component. Against the same candidate with replay
disabled, the maxima were 1.90e-6, 5.01e-9 and 0.000974 in the same units.
These pass the predeclared engineering limits of 1e-4, 1e-7 and 0.03,
respectively. This checks implementation equivalence; it is not a new
long-time physical validation of the potential.

Both implementations use 4,096 radial nodes (4,095 intervals) and the same
original checkpoint. Fresh exports, learned parameters, radial builders and
JET's nonpersistent folded-linear weights were verified against that
checkpoint. The interpolation implementations remain independent; matching
point counts does not mean bit-identical tables. JET's model Graph was observed
to replay normally despite its recorded torch.compile compatibility fallback.
The previous 320-versus-4,096-point speedup is not used for this qualification.

The experimental preset is
`lammps/presets/experimental-fixed4096-a100-fp32.json`. Build with
`unified.py build --experimental-fixed-grid`, then prepare the selected
OMAT modules from an existing, verified 4,096-point base bundle:

```bash
python lammps/unified.py prepare-fixed-grid --model "$COMPACT4096" \
  --base-modules "$BASE_MODULES4096" --output "$CANDIDATE_MODULES" \
  --r1-blocks 64
python lammps/unified.py run --lmp "$NATIVE/lmp-unified" \
  --model "$COMPACT4096" --modules "$CANDIDATE_MODULES" \
  --preset lammps/presets/experimental-fixed4096-a100-fp32.json \
  --case sto5000 --replay pair --warmup 100 --steps 1000 --output "$OUTPUT"
```

The public preparation command reproduced the selected CUDA sources exactly,
and the public run entry point passed a separate GPU smoke run. Unsupported
reciprocal execution modes and older native builds are rejected. The scope is
single-rank FP32, full local graphs, fixed orthogonal periodic cells and
cutoff plus internal buffer below half the shortest box dimension.

Evidence is under `mlip-unified-evidence/matched4096-745908/`, particularly
`final-omat-unified/{experiment,summary,acceptance,audit}.json`, the frozen module/native
manifests and driver in that directory, `checkpoint-provenance.json`,
`jet-folded-linear-proof.json`, `node-order-v2/`, and `release/omat-unified/`.
The earlier five-process OMAT confirmation remains in `final-omat/`; it
independently measured 1.3074x before adding the optional H1 GEMM build path.
The H1 option is disabled in the selected OMAT configuration.
Three unmeasured OMAT parameter searches were pruned after acceptance; they
are recorded as unmeasured in `adaptive-pruning.json`, not as negative results.

### OFF23 outcome and the retained case settings

The same protocol was completed for **MACE-OFF23 Medium / 5,184-atom water**.
The JET model was deployed from the corresponding OFF23 checkpoint and its
two 4,096-node tables and folded-linear weights were checked. Historical
MP-0 water timings are not the denominator for this comparison.

| OFF23 configuration | Median whole-step time (ms) |
|---|---:|
| Original unified 4,096-point configuration, Pair Graph on | 13.12690 |
| New candidate, Pair Graph off | 9.94990 |
| New candidate, Pair Graph on | 9.84362 |
| JET, model Graph replay on | 9.68932 |

OFF23 reaches **0.9843x** JET throughput, so the 1.2x requirement is **not
met** for this case. All five paired ratios are between 0.9837 and 0.9860.
The implementation reduces step time by about 25.0% relative to the original
unified 4,096-point configuration. Pair Graph saves another 0.10628 ms/step
relative to the same candidate without replay. Reaching 1.2x JET would require
8.07443 ms/step, a further reduction of about 18.0% from this candidate.
The preset records `performance_passed: false` for OFF23; the two-case target
has therefore not been achieved in full.

The actual-replay OFF23 audit passed against both controls. Relative to the
original 4,096-node implementation, maximum discrepancies were
8.60e-7 eV/Angstrom, 1.53e-9 eV/atom and 0.001061 bar for force, energy and
configurational pressure components. Relative to the same candidate without
Graph, they were 6.02e-7, 1.09e-9 and 0.000294 in the same units.

The experimental preset contains the following retained settings. Both cases
use exact XL row sharing, the R0 single-pass forward, four-coefficient vector
loads, reciprocal-edge R1 backward, GPU neighbor construction, parallel
displacement checks and cached geometry refresh.

| Setting | OMAT sto5000 | OFF23 water5184 |
|---|---|---|
| R1 launch-grid limit, blocks per compute unit | 64 | 64 |
| R1 forward path splitting | Disabled | Disabled |
| Internal node / edge ordering | Species + Morton / species + radius | Same |
| Internal neighbor buffer | 0.15 Angstrom | 0.5 Angstrom |
| Outer LAMMPS neighbor skin, also used by JET | 0.5 Angstrom | 0.5 Angstrom |
| H1 forward/backward batched FP32 GEMM | Disabled | Enabled, cuBLAS pedantic math |
| R0 gradients from retained harmonic basis | Disabled | Enabled |
| R0 grid limit | Original 3 blocks per compute unit | Original 3 blocks per compute unit |

The internal buffer changes neighbor-cache lifetime while retaining the
physical cutoff and the displacement validity test. H1 GEMM changes the
implementation of the existing channel maps; it retains full FP32 arithmetic
and the original weights. Deriving R0 angular gradients from the retained
harmonic basis changes floating-point evaluation order and passes the stated
equivalence limits.

Recent OFF23 ablations used two fresh processes per configuration, each with
100 warmup and 300 measured steps, except the initial one-process internal-skin
screen. The final confirmation above used five fresh processes and 1,000
measured steps. These are conditional comparisons within each ablation, and
their speedups should not be multiplied together.

| OFF23 ablation | Control -> candidate median (ms/step) | Decision |
|---|---:|---|
| H1 channel maps -> batched FP32 GEMM | 10.7822 -> 10.3475 | Keep |
| Split R1 paths in groups of two -> unsplit forward | 10.3526 -> 9.8492 | Keep unsplit after ordering/runtime changes |
| Direct R0 angular derivatives -> basis-derived derivatives | 9.8666 -> 9.8269 | Keep |
| R1 L2-only neighbor-gradient reads -> read-only-cache loads | 9.8037 -> 9.9188 | Keep original L2-only reads |
| R1 path-wise angular accumulation | 9.8037 -> 10.2311 | Exclude |
| R0 grid limit 3 -> 32 | 9.8058 -> 9.7837 | Exclude: below the predeclared 0.3% retention threshold |

R1 channel tiles, smaller reverse thread groups and force-contraction
factoring did not establish benefits and are excluded from the selected
recipe. Three R0 thread-layout candidates were rejected by the loader's
geometry checks, and a 16-warp R1 variant failed compilation. Those candidates
have no performance measurement and are not reported as slow implementations.
R0 block-count experiments retained the ABI, topology and thread-geometry
checks while explicitly admitting matching SM80 FP32 grid counts.

A separate Nsight Systems trace of the locked OFF23 candidate, with Graph
disabled and 41 force evaluations, measured R1 forward at 2.2714 ms and R1
backward at 3.1575 ms per call. Their combined 5.4289 ms is the main remaining
kernel cost. R0 forward/backward measured 0.6491/1.0607 ms. These profiler
averages identify the remaining work; the acceptance table uses the separate
unprofiled whole-step trials. Hardware L2-hit-rate counters were unavailable,
so cache-hit-rate improvements are not claimed.

Prepare the latest OFF23 follow-up through the same project entry point
(the timings immediately above describe the historical job 745908 recipe):

```bash
python lammps/unified.py prepare-fixed-grid --model "$OFF_COMPACT4096" \
  --base-modules "$OFF_BASE_MODULES4096" --output "$OFF_CANDIDATE_MODULES" \
  --r1-blocks 64 --r0-lower-gradients --off-next
python lammps/unified.py run --lmp "$NATIVE/lmp-unified" \
  --model "$OFF_COMPACT4096" --modules "$OFF_CANDIDATE_MODULES" \
  --preset lammps/presets/experimental-fixed4096-a100-fp32.json \
  --case water5184 --replay pair --warmup 100 --steps 1000 --output "$OFF_OUTPUT"
```

The main OFF23 evidence is in `final-off/`, `off/h1-gemm-v2/`,
`off/schedule-final/`, `off/schedule-combined/`, `off/reverse-final/`,
`off/r0-blocks/`, `profile-final-off/` and `release/off/`. Every final trial
freezes the driver, runtime helper, module/native manifests, model provenance
and configuration. `source/jet/full-source.tar.gz` records the exact available
JET sources because that copied checkout has no Git revision metadata.
`result-index.json` summarizes the two acceptance outcomes. Original
checkpoints, deployed JET models and input structures are preserved with
checksums in `release/reference-input-manifest.json`.

Both recipes were rebuilt through the public preparation command with
byte-identical selected CUDA sources, then exercised through the public run
command. Ten contract/audit tests and the original-input parity checks passed
after the final runtime changes (`final-code-check.json`). The final native
build also runs both cases: OFF23 was formally timed on that build, while
OMAT's five-process timing predates the R0 grid-admission extension. For OMAT,
the later build changes only R0 loading/admission code, passes a separate
same-frame force/energy/pressure check and a public Graph smoke run
(`release/common-native-omat/compatibility.json`). The smoke timing is kept
separate from the formal acceptance table.

## Selected configuration

The preset is `lammps/presets/unified-medium-a100-fp32.json`. It binds the
configuration to compact-model and input SHA-256 hashes. R0 and R1 here mean
the first and second message-passing interactions, respectively.

| Component | Decision | Evidence / interpretation |
|---|---|---|
| R0 multiple-order single-pass forward | Keep | Compared against the tile-gradient forward with the same receiver backward |
| R0 receiver backward | Keep | Compared against the one-pass forward with the prior backward |
| R1 receiver backward | Keep | Replaces the source-owned edgewarp8 alternative; uses shared receiver adjoints and register accumulation |
| Old R1 L2-load / register switches | Retain as alternative kernels | Factorial screening applies to the source-owned schedule; these switches are not extra layers on the selected receiver kernel |
| R1 forward multiplication reassociation | Default off | Final joint pruning cost was below 0.3%; optional variant remains available |
| Exact XL spline-row sharing | Keep | Water R1 rows reduce from 3 to 1; OMAT has no duplicate rows in these exports |
| GPU neighbor indexing | Keep | Verified with the selected fast message kernels, not only the capacity route |
| Device-property cache and parallel displacement guard | Keep | Separate runtime switches and ablations; neighbor validity criterion is unchanged |
| Cached inner edges / flat geometry refresh | Keep | Compared on the GPU-neighbor path in both systems |
| Reusing seven energy/virial slots | Default off without Graph | Small standalone effect; Graph enables stable buffers as a capture requirement |
| Shorter radial tables | Exclude from this preset | 512/1,024/2,048-point tests failed the declared energy or pressure limits against the full grid |

Pruning sub-percent changes is an engineering choice to reduce the number of
default options, not a statistical equivalence result. The initial screen has
20 configurations per model and includes timing outliers from overlapping GPU
work. It establishes numerical coverage and motivates candidates; final
selection uses serial follow-up jobs with no concurrent profiling by this
project.

## Pre-Graph selection measurements

Jobs 745809 and 745810 ran on the same A100-SXM-64GB. Each entry is the median
of three windows in one process; coordinates and velocities were restored
before each 100-step warmup and 300-step timing window. These are not three
independent process replicates. Every step requests the potential energy and
six configurational pressure components.

| Model | Native control | All candidate kernels/runtime, CPU neighbor indexing | Plus GPU neighbor indexing | Final reduced preset |
|---|---:|---:|---:|---:|
| OFF23 water | 20.8620 | 16.9918 | 14.8822 | 14.8799 ms/step |
| OMAT SrTiO3 | 24.9600 | 18.4352 | 17.8326 | 17.8849 ms/step |

The CPU-neighbor column is from job 745809; the other columns are from 745810.
Within job 745809 alone, GPU neighbor indexing reduced step time from 16.9918
to 14.8827 ms for water and from 18.4352 to 17.8369 ms for SrTiO3. The reduced
preset removes EV-buffer reuse and forward reassociation. Its three-window
ranges in job 745810 are 14.8756–14.8807 and 17.8746–17.9191 ms, respectively.

**The control is not official MACE ML-IAP.** It uses this unified native
runtime, R0 tile-gradient, upstream R1, shared rows and the same M0/M1 modules,
with the optional cache/guard/GPU-neighbor switches off. These ratios cannot
replace the project's historical official-baseline speedups.

The 40 original frozen-frame ablations passed component-wise limits of
1e-4 eV/Å for forces, 1e-7 eV/atom for potential energy and 0.03 bar for the six
configurational pressures. Their largest force discrepancies were
9.33e-7 eV/Å for OFF23 and 3.56e-6 eV/Å for OMAT. The selected GPU-neighbor
combination passed a separate six-frame check in job 745810. This is
equivalence against the declared native control, not a new test of the
underlying potential's physical accuracy.

Separate allocation traces in job 745802 show dense-to-shared peak live CUDA
device allocations of 1,335.74 → 1,015.82 MiB for water and
2,168.43 → 2,168.43 MiB for SrTiO3. The water saving is 319.92 MiB, entirely
from R1 sharing in this export. This metric excludes CUDA context/driver
overhead and is not an NVML process-memory peak. It was measured before adding
the GPU-neighbor change and Graph; final-profile records report their peaks
separately.

## Build and run

Follow the pinned base/patch instructions in [xl.md](xl.md). Build the module
bundle once. `build_unified.py` builds the non-Graph binary by default; add
`--graph` for optional pair Graph support, or `--md-graph` for both pair and
restricted NVE MD Graph support. Replay is off by default. All three builds
use the same module bundle and selected preset.

```bash
python lammps/build_unified.py --build "$BASE_BUILD" --xl-source "$XL" \
  --lammps-source "$LAMMPS" --output "$GRAPH_NATIVE" --graph
python lammps/run_unified.py --lmp "$GRAPH_NATIVE/lmp-unified" \
  --model "$COMPACT" --modules "$MODULES" \
  --preset lammps/presets/unified-medium-a100-fp32.json \
  --case sto5000 --output "$RUN_OUTPUT" --warmup 100 --steps 1000
```

Add `--graph` to the runner for pair replay, or `--md-graph` for the NVE
extension described below. Use a new output directory for each run. The
runner checks the model, structure, module bundle and native
executable hashes and records the actual environment and activation evidence.
`--reuse` on the builder can reuse unchanged, checksum-verified objects from
one of its earlier builds; the manifest preserves their original compile
commands and parent-manifest hashes.

## Project entry point

`python lammps/unified.py` provides `build`, `prepare`, and `run` commands for
this combined runtime. `build` compiles one binary containing both optional
Graph implementations; `prepare` generates the row-aware Medium bundle;
`run --replay off|pair|md` selects replay scope. Replay defaults to `off`.
The run command defaults to the selected A100 FP32 preset, while an explicit
`--preset` retains access to recorded alternatives.

The public runner uses `mace_md_lab.unified_runtime` for configuration, LAMMPS input
generation, environment setup, execution and actual-kernel activation checks.
The ablation drivers import the same runtime. Production execution no longer
imports `ablate_unified.py`. The original `build_unified.py`, `prepare.py`,
and `run_unified.py` commands remain compatible with archived experiments;
`--graph` and `--md-graph` remain legacy aliases for `--replay pair` and `md`.

This project entry point builds on the pinned XL/LAMMPS base described in
[xl.md](xl.md#unified-medium-qualification-before-cuda-graph-replay). It does not download or
replace those dependencies. The preset retains model/data/module identity
checks. Consolidating the Python entry points leaves the compiled numerical
kernels and accepted native binary unchanged.

The project-interface refactor reproduces all 24 archived timing inputs byte
for byte and their kernel-activation checks. CPU-only checks cover all three
replay modes, their legacy aliases, both model manifests, and the existing
eight audit tests. The runtime was placed in the installable Python package
after an initial sibling-module import failed under the standalone test
loader. The corrected checks pass. No new native MD trajectory was launched
for this interface change. Records are in
`mlip-unified-evidence/project-integration/`.

## Pair Graph implementation and qualification

`MLIP_GRAPH_REPLAY=1` captures flat edge-geometry refresh, the M0/R0/M1/R1
model path, force scatter and global energy/virial reduction. LAMMPS force
clearing, integration, neighbor checks/rebuilds, communication, host copies
and output remain outside capture. This is pair-force replay; it does not
alter the integrator as the original 745642 NVE prototype did.

The implementation invalidates its executable graph after topology changes,
changed buffer pointers or an ineligible tally request. It warms the model
on an ordinary topology-build step, then captures a subsequent stable step.
The end-of-model fence is omitted only during capture, and one M1 clearing
operation uses its existing execution stream. Stable EV buffers are required
in Graph mode, even though the pre-Graph preset leaves their reuse off.
Unsupported precision/cell/execution modes fail explicitly.

`qualify_graph.py` first runs a Graph trajectory and selects six saved force
frames with explicit replay markers spanning topology generations. It
recomputes those exact coordinates with Graph off and with the original
non-Graph control binary. Only passed audits proceed to serial comparisons
of control, selected preset, selected preset with stable EV buffers, and
Graph. The last pair isolates replay from buffer reuse. Three independently
started processes per configuration alternate their execution order.

`profile_unified.py --graph` separately checks actual CUDA Graph launch APIs
and measures device allocations. Profiler runs are excluded from all timing
windows.

### Serial final comparison (job 745824)

All four variants use the same Graph-capable binary; replay is disabled except
in the last column. This also holds the stream-compatible M1 clearing change
constant. Each value is the median of three independently started processes,
with 100 warmup and 300 measured steps per process.

| Model | Native control | Reduced preset | Preset + stable EV buffers | Preset + buffers + Graph |
|---|---:|---:|---:|---:|
| OFF23 water | 20.9062 | 14.9536 | 14.8747 | 14.9556 ms/step |
| OMAT SrTiO3 | 24.1692 | 17.9118 | 18.0343 | 17.8095 ms/step |

The corresponding reduced-preset and Graph times per atom are 2.8846 and
2.8850 µs/atom/step for water, and 3.5824 and 3.5619 µs/atom/step for SrTiO3.
Graph does not improve the selected water preset in this test. For SrTiO3 it
reduces the median by 0.1023 ms/step (0.57%) relative to the selected preset.
The buffer-matched comparison gives a 1.25% median step-time reduction, but
the three buffer-only timings vary appreciably; this is not evidence for a
precise universal 1.25% effect. Replay remains an explicit option.

All measured values, without excluding outliers:

| Model / configuration | Process 1 | Process 2 | Process 3 |
|---|---:|---:|---:|
| OFF23 control | 31.6608 | 20.8908 | 20.9062 |
| OFF23 selected | 14.9587 | 14.9536 | 14.9130 |
| OFF23 selected + buffers | 14.8677 | 14.8747 | 14.9253 |
| OFF23 Graph | 17.1062 | 14.9537 | 14.9556 |
| OMAT control | 24.1247 | 26.5410 | 24.1692 |
| OMAT selected | 17.9094 | 17.9118 | 18.0472 |
| OMAT selected + buffers | 18.2685 | 17.8664 | 18.0343 |
| OMAT Graph | 17.8083 | 17.8095 | 17.8105 |

These runs used one allocated GPU and no concurrent profiling by this project;
the node was shared with other users. There are visible timing outliers.
Three processes establish a reproducible functional comparison, not a tight
confidence interval for small performance differences.

Actual-replay same-coordinate validation:

| Model / reference | Max force component (eV/Å) | Max energy (eV/atom) | Max configurational pressure component (bar) |
|---|---:|---:|---:|
| OFF23 / same binary, Graph off | 6.54e-7 | 1.10e-9 | 3.71e-4 |
| OFF23 / original non-Graph control | 7.84e-7 | 1.01e-9 | 4.87e-4 |
| OMAT / same binary, Graph off | 2.63e-6 | 8.08e-9 | 1.71e-3 |
| OMAT / original non-Graph control | 3.28e-6 | 5.82e-9 | 2.81e-3 |

The OFF23 audit selected replay steps 2, 18, 36, 58, 79 and 96, spanning
topology generations 1, 7, 14, 23, 31 and 38. The OMAT audit selected steps
2, 20, 41, 61, 80 and 100, spanning generations 1, 2, 4, 6, 7 and 9. During
these 100-step audits, water recorded 34 captures / 27 replays / 40 topology
builds, versus 9 / 83 / 9 for SrTiO3. Thus the selected neighbor policy gives
water much fewer opportunities to reuse a captured graph. The initial graphs
contain 49 and 55 nodes, respectively. These counters alone do not quantify
the time spent capturing or explain every timing outlier.

Separate 40-step Nsight runs recorded zero Graph launches with replay off,
and 25 CUDA Graph launch API calls for water / 37 for SrTiO3 with replay on.
These API counts include the first launch after each capture. Peak live CUDA
device allocations with the final shared-row/GPU-neighbor configuration were
1,015.85 → 1,015.91 MiB (Graph off → on) for water and
2,168.46 → 2,168.46 MiB for SrTiO3. Context/driver overhead is excluded.

Job 745872 passed eight focused regression tests covering the existing
Medium generators, independently selectable variants, FP32/FP64 code
generation and frozen-frame audit failures. Both the pre-Graph and Graph
runner entry points also completed real GPU smoke runs. FP64 code-generation
coverage does not constitute FP64 runtime qualification.

Historical job 745642 used 320 radial points, whereas this qualification
uses 8,192. Its 11.805 ms/step result is therefore not a same-model-numerics
performance comparator. Historical JET water also used MP-0 rather than this
OFF23 model. A new matched JET benchmark is required before claiming a new
JET-relative speedup.

## Historical-performance regression on one A100: job 745908

On 2026-12-10, a ten-hour allocation on gn4 reserved one A100-SXM-64GB
(`GPU-8e80d9d7-5c95-2602-7372-cdeb499b9fac`). This regression uses OMAT-0
Medium, 5,000-atom SrTiO3, FP32, one MPI rank, NVE at 0.5 fs, and the same
input-data checksum as job 745642. Every configuration requests potential
energy and six configurational pressures each step. Three independent
processes per configuration run serially in rotating order, each with 100
warmup steps and 300 measured steps. Profiling and frozen-frame audits are
separate from throughput measurements.

The historical 320-point compact model and the 8,192-point model were
compared as parsed objects: changing only `compact_radial.num_spline_points`
makes them identical. The unified modules remain checksum-verified against
the full-grid model; the diagnostic driver explicitly verifies this sole
model-field difference before reusing them for the grid experiment.

| Runtime / radial points | Graph | Median ms/step | Median µs/atom/step | Three process values, ms/step |
|---|---|---:|---:|---|
| Preserved historical binary / 320 | Force + NVE integration | 11.6911 | 2.3382 | 11.6911, 11.6904, 11.7871 |
| Preserved historical binary / 8,192 | Force + NVE integration | 18.3540 | 3.6708 | 18.3540, 18.3450, 18.4740 |
| Unified selected kernels / 320 | Pair force | 11.1619 | 2.2324 | 11.1191, 13.9255, 11.1619 |
| Unified selected kernels / 8,192 | Pair force | 17.8230 | 3.5646 | 17.7968, 17.8230, 17.8300 |
| Preserved historical binary / 320 | Off; parallel guard retained | 11.7834 | 2.3567 | 11.7717, 11.7834, 11.8895 |
| Unified selected kernels / 320 | Off; stable EV buffers retained | 11.2048 | 2.2410 | 11.2048, 11.1778, 11.2198 |
| JET | Model replay active | 14.2663 | 2.8533 | 14.2552, 14.2663, 14.2806 |

Within the identical unified runtime, increasing the grid from 320 to 8,192
adds 6.6611 ms/step to these medians. The unified runtime is faster than the
preserved historical binary at both grid sizes. The earlier comparison of
11.805 versus 17.810 ms therefore mixed interpolation-grid configurations;
it did not establish a regression caused by kernel integration.

The ratio of JET's median to the unified 320-point median is 1.2781. The
13.9255 ms observation is retained: three processes and this broad range
do not establish a precise or universally stable speedup. The 320-point
measurement is an approximation candidate, not an extension of the
full-grid preset's numerical qualification. JET requests compilation but
logs the same `InternalTorchDynamoError` compatibility fallback to
uncompiled execution as the historical experiment; its model Graph replay
log is present in every successful timing run.

Six actual unified Graph-replay frames (steps 2, 20, 41, 61, 80 and 100)
were evaluated at identical coordinates. Historical binaries and JET read
fresh data for each snapshot, avoiding reliance on their `read_dump`
synchronization behavior. JET clears and reinitializes each snapshot within
one process, and evaluates twice before saving observables.

| Comparison on six snapshots | Max force difference, eV/Å | Max energy difference, eV/atom | Max configurational-pressure difference, bar | Existing strict limits |
|---|---:|---:|---:|---|
| Unified Graph on/off, same 320-point model | 2.7210e-6 | 3.0511e-9 | 0.002105 | Pass |
| Historical/unified, same 320-point model | 2.6400e-6 | 3.5817e-9 | 0.001133 | Pass |
| Historical/unified, same 8,192-point model | 2.7140e-6 | 8.3729e-9 | 0.001339 | Pass |
| Unified 320 versus 8,192 points | 2.6893e-5 | 9.8004e-8 | 0.676271 | Pressure fails |
| JET versus unified 8,192 points | 8.9420e-6 | 6.1456e-7 | 0.196506 | Energy and pressure fail |

The initial input configuration, considered separately from the six replay
snapshots, has a 320-versus-8,192 energy difference of 1.0618e-7 eV/atom and
a largest pressure-component difference of 1.7366 bar. Thus the six-frame
maximum is not a bound on the entire trajectory. The existing thresholds
are implementation-equivalence limits against the declared native
reference; they are not independent criteria for physical model accuracy.
Neither the short grid nor JET passing a different accuracy budget can be
inferred from these tests. Long-trajectory validation is not part of this
regression. The default preset remains at 8,192 points.

Nsight Systems used `--cuda-graph-trace=node`, so replayed kernels are
included rather than only ordinary topology-build steps. Both grids have
37 Graph launch API calls over the separate 40-step profile and 41 calls
of each listed kernel including setup. Means below use the last 20 calls.
These profiled durations are diagnostic and do not replace whole-step
timings collected without the profiler.

| Kernel | 320 points, ms/call | 8,192 points, ms/call |
|---|---:|---:|
| R1 forward | 1.8995 | 4.2251 |
| R1 fused reverse | 3.4751 | 5.5526 |
| R0 forward | 0.6261 | 1.1695 |
| R0 coordinate reverse | 1.2683 | 1.6656 |

Peak live CUDA device allocations increase from 643.4493 to 2,168.4571 MiB.
This grid-dependent difference must not be attributed to exact XL row
sharing; OMAT has no duplicate rows in this export. No L2 hardware counters
were collected, so a specific cache-hit-rate explanation is not established.

An independent short-grid follow-up keeps pair Graph and stable EV buffers
enabled and tests the two remaining runtime/kernel choices in a 2×2 design.
Each cell again has three fresh processes in rotating order.

| Neighbor preparation | R1 forward reassociation | Median ms/step | Range, ms/step |
|---|---|---:|---|
| GPU | Off, selected configuration | 11.1643 | 11.1577–11.2150 |
| GPU | On | 11.1525 | 11.1184–11.1724 |
| CPU | Off | 11.8521 | 11.8281–11.8665 |
| CPU | On | 11.8134 | 11.8013–11.8261 |

GPU neighbor preparation saves 0.6878 ms with reassociation off and
0.6609 ms with it on. Reassociation alone saves only 0.0118 ms (0.11%)
on the GPU-neighbor path in this sample. All three alternatives pass
same-coordinate checks against the selected 320-point configuration:
force differences are at most 2.50e-6 eV/Å, energy differences at most
4.53e-9 eV/atom, and pressure differences at most 0.00135 bar. These
observations support retaining GPU neighbor preparation and leaving
reassociation optional. They do not establish statistical equivalence.
The follow-up's selected median reproduces the original 11.1619 ms median;
the original 13.9255 ms observation remains in the record.

Evidence directories within the job workspace are `initial` (inputs,
hashes, logs and timing summaries), `numerical` (same-coordinate snapshots,
force/energy/pressure comparisons), and `profiles` (node traces and their
summaries), and `bridge320` (the short-grid 2×2 follow-up). The local evidence
bundle records all scripts and the Slurm
allocation separately from the implementation release archive.

## Retained OMAT 320-point performance candidate

The explicit preset `lammps/presets/unified-omat-320-a100-fp32.json`
retains the selected 320-point configuration, with stable energy/virial
buffers enabled both with and without Graph. Its status is
`retained-performance-candidate`. It covers only OMAT-0 Medium / 5,000-atom
SrTiO3 / one A100 / FP32 / fixed-cell NVE. The full-grid Medium preset
remains unchanged; this retention does not qualify OFF23 at 320 points.

A reanalysis of the same six snapshots against the same 8,192-point
reference gives maximum pressure differences of 0.675236 bar for the
historical 320-point runtime and 0.676271 bar for the unified 320-point
runtime. Their mutual difference is only 0.001133 bar. Thus the larger
reference-grid difference was already present in the historical version;
it is not evidence of new pressure degradation caused by unification or
Graph replay. The reanalysis and original-source hashes are recorded in
`mlip-unified-evidence/regression-745908/pressure-reference-comparison.json`.

The candidate preserves the measured model SHA, input-data SHA, selected
switches and Graph-capable executable. A separate module bundle is built
directly against the 320-point model, so the normal runner verifies the
correct model manifest without a diagnostic bypass. Module sources and
cubins are compared with the measured bundle; any changed selected cubin
requires a same-coordinate audit before retention completes.

The retained cluster directory is
`/home/wuzhihong/mlip-unified-dec10/retained-omat320`. It contains inputs,
native executable and build provenance, generated modules, the preset,
module comparison, two public-runner smoke records, and `retention.json`.
From an allocated GPU shell with the project's environment loaded:

```bash
r=/home/wuzhihong/mlip-unified-dec10
b="$r/retained-omat320"
python "$r/repo/lammps/run_unified.py" \
  --lmp "$b/native/lmp-unified" \
  --model "$b/inputs/omat-320.json" \
  --modules "$b/modules" \
  --preset "$b/unified-omat-320-a100-fp32.json" \
  --case sto5000 --warmup 100 --steps 300 --graph \
  --output "$r/omat320-new-run"
```

Use a fresh output directory for each run; omit `--graph` for the same
buffered configuration without replay. The runner verifies model, input,
module and executable hashes and checks actual module/replay activation.
The smoke records validate this retained entry point, not a new repeated
performance estimate. The reported performance remains the three-process
745908 result above. The recorded 320-versus-8,192 interpolation differences,
including the 1.7366 bar initial-frame maximum, remain applicable. Long NVE
energy conservation and NPT thermodynamic validation have not been performed.

## Fixed-grid NVE MD Graph extension

This extension keeps the selected Medium kernels, runtime switches, model
files and 8,192-point grids fixed. It adds LAMMPS force clearing and both
Verlet integration kernels to the existing geometry/model/scatter/global
energy-virial graph. It does not tune the interpolation grid. Build with
`build_unified.py --md-graph` and run with `run_unified.py --md-graph`;
`--graph` continues to select pair-force replay, and omitting both flags
disables replay.

The replay segment is force clearing → geometry refresh → M0/R0/M1/R1 →
force scatter and global energy/virial reduction → final NVE half kick of
the current step → initial half kick and coordinate drift of the next step.
The next iteration skips the already executed initial integration. This
cross-step schedule is restricted to one rank, atomic FP32 direct-speed
execution, a fixed orthogonal periodic cell, all-atom `nve/kk`, and the
`xl/pair/observables` sampler. The sampler reads only current pair tallies.
Other fixes are rejected explicitly. Neighbor communication/checks/rebuilds
and host tally copies remain outside capture.

Output steps, run boundaries, outer neighbor-rebuild steps and ineligible
pair tallies use the ordinary ordering. Inner topology changes discard the
old graph. Captured pointers, topology generation, timestep and integration
mode are checked before replay. Device coordinate/velocity/force ownership
is marked after replay. At run exit there is no pending initial integration.

`qualify_md_graph.py` first records 80 consecutive steps with Graph disabled
and with MD Graph enabled. A 16-step warmup/run boundary and output every
17 steps exercise the ordinary paths as well as capture/replay. It checks
each recorded update against the two Verlet half kicks and coordinate drift,
then compares the trajectories by atom ID. Selected replay, first-launch and
neighbor-rebuild frames are recomputed at identical coordinates with the
previous non-Graph executable. The acceptance limits are 1e-10 Å and
1e-10 Å/ps for the integration equations, 1e-5 Å and 1e-3 Å/ps for the short
trajectory coordinate/half-step-velocity comparison, and the existing
1e-4 eV/Å, 1e-7 eV/atom and 0.03 bar for frozen-frame force, energy and
pressure comparisons. These are implementation checks, not long-time
thermodynamic qualification.

Only successful audits proceed to serial fresh-process comparisons of the
selected non-Graph preset, its stable-buffer variant, pair Graph and MD
Graph. Model/data/module/executable hashes bind the timing runs to the
qualified artifacts. Separate Nsight node traces check that force clearing
and both NVE kernels actually execute as graph nodes.

### MD Graph numerical checks (job 745908)

Both models passed the 80-step integration and trajectory checks with the
frozen 8,192-point artifacts. The largest residuals in the individual Verlet
updates were 7.11e-15 Å in position and 1.42e-14 Å/ps in velocity. Output steps
17, 34, 51 and 68, and run endpoints 16 and 80, retained ordinary ordering.
OMAT exercised one outer neighbor rebuild; water exercised ten. The audit
covered 11 captures and 57 replays for OMAT, and 26 captures and 20 replays
for water. Audit tracing is disabled in performance measurements.

| Model | Max trajectory position difference, Å | Max half-step velocity difference, Å/ps | Frozen frames | Max force difference, eV/Å | Max energy difference, eV/atom | Max configurational-pressure difference, bar |
|---|---:|---:|---:|---:|---:|---:|
| OMAT SrTiO3, 5,000 atoms | 3.2413e-8 | 3.4039e-6 | 9 | 2.7042e-6 | 8.3295e-9 | 0.0015881 |
| OFF23 water, 5,184 atoms | 1.4253e-7 | 8.5710e-5 | 10 | 7.1338e-7 | 1.9385e-9 | 0.00037474 |

Trajectory columns compare MD Graph against Graph disabled in the same new
binary. Frozen-frame columns compare actual MD Graph forces and tallies
against `native-v4`, the previous non-Graph executable, at identical
coordinates. Maximum differences over the diverging 80-step trajectories
are reported separately in each `audit.json`; they are not substituted for
same-coordinate implementation checks.

An initial audit attempt failed because the diagnostic mass writer treated
an empty Kokkos mirror's non-null pointer as evidence of per-atom masses.
The corrected writer tests LAMMPS' actual `atom->rmass` flag. This changed
only audit output; both audits were rerun with the final binary. The failed
attempt remains archived. Another task built that binary successfully but
then failed while sourcing the environment twice; fresh-shell qualification
completed successfully. Early timing/profile tasks stopped before execution
because passed audit records were not yet present. All accepted results
below use the final executable SHA-256
`8082e7027cf33a6eaaaf03bf6b142d85bc6507e62748e433ffbf4f2f34c556cd`.

### MD Graph serial timing (job 745908)

The same allocated A100-SXM-64GB and final binary ran all 24 timing processes
serially, with rotating/reversed order across the two cases and four modes.
Each process starts from the same input, warms for 100 steps and measures
300 steps. Every step requests potential energy and all six configurational
pressure components. Profiling follows these measurements in the serial
worker; it does not overlap them. All modes retain the original models,
selected kernels, exact row sharing and runtime switches.

| Model | Selected preset, Graph off | Stable EV buffers, Graph off | Pair Graph | MD Graph |
|---|---:|---:|---:|---:|
| OMAT SrTiO3, 5,000 atoms | 17.9272 | 17.8777 | 17.8265 | 17.8254 ms/step |
| OFF23 water, 5,184 atoms | 14.9249 | 14.8806 | 14.9620 | 14.9636 ms/step |

All individual process measurements, in repeat order, are retained:

| Model / mode | Repeat 1 | Repeat 2 | Repeat 3 |
|---|---:|---:|---:|
| OMAT / selected | 17.9272 | 17.9292 | 17.9238 |
| OMAT / buffered | 17.8772 | 17.8777 | 17.8785 |
| OMAT / pair_graph | 17.8265 | 17.8254 | 17.8273 |
| OMAT / md_graph | 17.8238 | 17.8292 | 17.8254 |
| OFF / selected | 14.9240 | 14.9249 | 14.9556 |
| OFF / buffered | 14.8806 | 14.9222 | 14.8742 |
| OFF / pair_graph | 14.9670 | 14.9620 | 14.9426 |
| OFF / md_graph | 14.9636 | 14.9810 | 14.9401 |

Adding force clearing and Verlet integration to Pair Graph reduces the OMAT
median by only 0.00110 ms/step and increases the water median by
0.00167 ms/step. Both differences are smaller than the observed replicate
ranges. Three independent processes do not establish a stable benefit from
this extension. MD Graph remains an explicit experimental option; the
selected non-Graph preset and optional Pair Graph remain available.

The combined buffer/MD Graph path is 0.10180 ms/step faster than the selected
non-Graph preset for OMAT, while water is 0.03870 ms/step slower. These
combined differences must not be attributed entirely to the newly captured
integration operations. The buffer-only and Pair Graph columns provide the
necessary controls.

In each 100+300-step timing process, OMAT records 33 inner topology builds;
Pair Graph has 33 captures and 335 replays, while MD Graph has 34 captures
and 332 replays. Water records 157 inner topology builds; Pair Graph has
136 captures and 108 replays, while MD Graph has 136 captures and 106
replays. The counters include setup. Water therefore offers fewer consecutive
replay steps. These counts establish execution behavior, not a quantitative
attribution of all timing differences to topology or capture overhead.

### MD Graph node verification and memory

Separate Nsight Systems traces use `--cuda-graph-trace=node` over 20 warmup
and 20 additional steps. The force-clear `Zero` kernel and both
`FixNVEKokkos` integration functors have nonzero `graphNodeId` only with MD
Graph enabled. Each of the three kernels executes 35 times as a graph node
for OMAT and 23 times for water. Pair Graph records zero graph-node calls
for these kernels, which remain ordinary launches. Thus the small measured
extra benefit is not caused by failure to enable the requested graph scope.

| Model | Pair Graph CUDA allocation peak, MiB | MD Graph CUDA allocation peak, MiB |
|---|---:|---:|
| OMAT SrTiO3 | 2168.4571 | 2168.4571 |
| OFF23 water | 1015.8539 | 1015.9132 |

These are peak live CUDA device/array/static allocations from independent
traces, excluding driver/context overhead and host/managed storage. They
are not NVML process-memory peaks. The extension produces no material
change in this measured allocation footprint.

The qualified binary is
`/home/wuzhihong/mlip-unified-dec10/native-mdgraph-v2/lmp-unified` on the
cluster. The public runner uses the same modules and preset as Pair Graph:

```bash
r=/home/wuzhihong/mlip-unified-dec10
python "$r/repo/lammps/run_unified.py" \
  --lmp "$r/native-mdgraph-v2/lmp-unified" \
  --model /home/wuzhihong/md-transfer-5090-yTa87l/transfer-a7uQuy/omat.json \
  --modules "$r/modules-omat" \
  --preset "$r/repo/lammps/presets/unified-medium-a100-fp32.json" \
  --case sto5000 --warmup 100 --steps 300 --md-graph \
  --output "$r/omat-mdgraph-new-run"
```

For water use `off.json`, `modules-off`, and `--case water5184`. Use a fresh
output directory. Replace `--md-graph` with `--graph` for Pair Graph, or omit
both options for the selected non-Graph preset. The runner's JSON record
and printed result distinguish `graph_replay` from `md_graph` explicitly.
The new MD Graph qualification covers these 8,192-point configurations;
no new interpolation-grid search or long NVE/NPT qualification was performed.

The six MD-audit unit tests and two existing frozen-frame audit tests pass.
An unsupported `ave/time` sampler is rejected by the native MD Graph guard.
Both cases pass the public `run_unified.py --md-graph` entry-point smoke
test; those 10+30-step smoke timings are not performance estimates. Re-reading
all saved states with the final stricter audit reader reproduces the accepted
integration and trajectory metrics exactly. A file-handle warning in that
reader was corrected and its six tests rerun successfully.

The local evidence root is
`/home/ljcgroup/wuzhihong/mlip-unified-evidence/mdgraph-745908`.
`results.json` consolidates checked artifact identities, audits, all timing
replicates and node-trace summaries. `collate.py` reproduces that summary.
`remote/` retains raw audit states, frozen-frame reruns, timing logs, Nsight
traces, public-runner records, task scripts and exit statuses, including
failed attempts. The native binary/generated sources and executed Python
source snapshots are archived separately from the final repository sources.
