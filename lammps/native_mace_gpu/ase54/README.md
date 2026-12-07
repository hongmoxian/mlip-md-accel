# Single-GPU MACE MD in LAMMPS

Use `pair_style ase54` to run the project's optimized FP64 MACE 5+4 evaluator with LAMMPS integrators. The pair supplies the potential energy, atomic forces and six components of the global configurational virial. It tracks periodic images under a changing triclinic cell. The same executable runs the qualified MACE-MP-0 Small and Medium checkpoints for NVE and fully flexible NPT. Select one checkpoint in `pair_coeff`. The evaluator chooses the scalar or scalar-and-vector message kernels when the checkpoint is loaded. Both models were tested with one NVIDIA GPU, one MPI rank, three periodic dimensions, atomic data with dense stable IDs, and metal units.

## Build

Activate the Linux CUDA environment used by the optimized ASE evaluator. It must provide the project package, MACE, Triton, PyTorch with raw CUDA graph handles, and matching Python headers and shared library. Use the LAMMPS static CMake/Unix Makefiles build with CUDA support and the pair-style plugin registry used by this project. Set `LAMMPS_SRC` to its source tree's `src` directory and `LAMMPS_BUILD` to its configured build directory. From the checkout root run

```sh
pairdir="$PWD/lammps/native_mace_gpu/ase54"
python "$pairdir/build.py" --src "$LAMMPS_SRC" --build "$LAMMPS_BUILD" --out "$PWD/build-ase54"
export PYTHONPATH="$pairdir:$PWD/src:$PYTHONPATH"
export OMP_NUM_THREADS=1
build-ase54/lmp-ase54 -in in.md
```

## Run

The following input uses Cu and a 0.5 fs step. List one element per LAMMPS atom type after the checkpoint. For the Au/water reference data the type order is `Au O H`. A 0.65 Å candidate-list buffer is the default.

```lammps
units metal
atom_style atomic
boundary p p p
read_data cu.data
pair_style ase54 0.65
pair_coeff * * small.model Cu
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
timestep 0.0005
fix integrate all nve
compute cfg all pressure NULL pair
fix sample all ave/time 1 1 1 c_thermo_pe c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]
run 5000
```

For a fully flexible MTK NPT run on initially orthogonal data, insert `change_box all triclinic` after `read_data` and use the following integrator. The temperature is 300 K and the external pressure is 1 bar. The damping times are in ps.

```lammps
fix integrate all npt temp 300 300 0.05 tri 1 1 0.5 tchain 3 pchain 3 mtk yes
```

## Geometry and output

LAMMPS supplies a full list of candidate periodic images. The pair caches integer image indices until a displacement and cell-deformation bound calls for an update. At each force call the GPU uses the current coordinates and cell to select edges at the physical cutoff and feed the receiver/species layout to the ASE 5+4 message kernels. A capacity increase repeats the current force call before LAMMPS receives any output. Coordinates and lattice vectors are uploaded together. Forces, energy and virial are returned together with one stream synchronization on an ordinary step.

The six values collected above are LAMMPS pair pressures in bar, ordered xx, yy, zz, xy, xz, yz. ASE stress has the opposite sign and uses xx, yy, zz, yz, xz, xy in eV/Å³. Temperature and kinetic stress belong to the integrator/thermodynamic output. The pair expects full unexcluded atomic neighbor lists and supports global energy and virial. Multi-rank domain decomposition and per-atom energies/virials are outside this implementation.
