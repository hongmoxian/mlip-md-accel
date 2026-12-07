# Run the single-GPU NVE scaling comparison

Use the same FP64 Small or Medium checkpoint for all three routes. Route 1 uses standard ASE VelocityVerlet with MACECalculator. Route 3 uses the LAMMPS ase54 pair. Route 5 uses the native LAMMPS XL runtime with compiled message kernels, shared spline rows and the global pair tally fix. Both LAMMPS routes request pair energy and configurational pressure every step.

1. Create an empty working directory and link the repository there as `checkout`. Install the [MACE runtime](../../../README.md) and build [the ase54 executable](../../../lammps/native_mace_gpu/ase54/README.md) and [the row-aware XL executable](../../../docs/xl.md) for the allocated GPU. Add the project and the ase54 Python modules to the Python environment used by the embedded interpreter. A single MPI rank and one GPU are required.
2. Export compact models with 8,192 spline points for the elements in each system, separately for each model size. The water runs reused the existing Cu/Au/O/H export. The oxide export contains Sr/Ti/O. Place the exports in the working directory as `water-small.json`, `water-medium.json`, `oxide-small.json` and `oxide-medium.json`. Prepare the matching modules with `python checkout/lammps/prepare.py --spline-rows --arch "$ARCH" --model "$tag-$size.json" --out "mod-$tag-$size-$ARCH"`. The architecture values are 70 (V100) and 120 (RTX 5090).
3. Generate the reference once per system and checkpoint. The reference script verifies that the initial 5,184-atom water and 5,000-atom oxide coordinates repeat the 648- or 625-atom input exactly, including species and periodic cell. It evaluates the smaller periodic input with the original CPU MACE model, scales the extensive energy by eight, maps forces by atom and keeps the intensive stress. The timing jobs use the full-sized files with their own velocities. Each available GPU route checks its full initial state against this reference before timing.

From the working directory select one size, checkpoint, system and GPU architecture. Set `PAIR3` and `PAIR5` to absolute executable paths. Point the NVRTC loader and XL runtime to the matching CUDA installation as required by the build.

```bash
bench="$PWD/checkout/paper/benchmarks/mace-md-scaling"
size=small
case=water5184
export ARCH=70
export MODEL_PATH="/absolute/path/to/small.model"
export PAIR3="/absolute/path/to/lmp-ase54" PAIR5="/absolute/path/to/lmp-rows"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MLIP_LMP_FLAT_EDGE_REFRESH=1
python "$bench/reference.py" "$case" "$size" "$MODEL_PATH"
python "$bench/matrix.py" "$case" "$size"
```

Repeat with `sto5000` and the Medium checkpoint. Keep each run inside an exclusive single-GPU allocation, with `nvidia-smi` available. Each process restarts from the supplied input and performs 16 warmup and 64 timed steps. The runner interleaves eight window orders across the three configurations. A CUDA allocation failure terminates that route and the remaining routes continue. Reusing the working directory resumes completed windows. Use a fresh directory when changing the software, inputs or hardware.

After all four model/system groups on a card finish, run the collector. It verifies the eight successful timing records or an explicit allocation failure, checks memory samples against the PID and GPU UUID and rejects competing compute processes. It writes per-window records, per-route summaries and common-baseline speedups.

```bash
python "$bench/collect.py" "$PWD" --arch "$ARCH"
```
