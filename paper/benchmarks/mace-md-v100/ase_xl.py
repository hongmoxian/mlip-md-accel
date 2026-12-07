"""Time a complete ASE MD window using a checkpoint-specific native XL export."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import units
from ase.io import read
from ase.md.nose_hoover_chain import MTKNPT
from mace_md_lab.portable.xl_md import cell_calculator, cli_backend, prepare


def time_window(advance, steps):
    start = perf_counter()
    advance(steps)
    return 1000 * (perf_counter() - start) / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ensemble", choices=("nve", "npt"), required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5000)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1:
        parser.error("steps and warmup must both be positive")
    atoms = read(args.data, format="lammps-data", atom_style="atomic", units="metal")
    graph_stats = {}
    with cli_backend():
        if args.ensemble == "nve":
            dynamics = prepare(atoms, args.model, args.modules, 0.5)
            dynamics.advance(args.warmup)
            elapsed = time_window(dynamics.advance, args.steps)
            energy, forces, stress = dynamics.energy, dynamics.forces, dynamics.stress
            del dynamics
        else:
            with cell_calculator(atoms, args.model, args.modules) as calculator:
                atoms.calc = calculator
                dynamics = MTKNPT(atoms, timestep=0.5 * units.fs, temperature_K=300,
                                  pressure_au=0.0001 * units.GPa, tdamp=50 * units.fs,
                                  pdamp=500 * units.fs)
                dynamics.run(args.warmup)
                before = calculator.prepared.rebuilds
                elapsed = time_window(dynamics.run, args.steps)
                graph_stats["graph_rebuilds"] = calculator.prepared.rebuilds - before
                energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
                atoms.calc = None
                del dynamics, calculator
        if not all(np.isfinite(value).all() for value in (energy, forces, stress)):
            raise ValueError("Nonfinite energy, force or stress at the end of the timing window")
    print(json.dumps(dict(ensemble=args.ensemble, steps=args.steps, ms_per_step=elapsed, **graph_stats,
                          total_energy_eV=float(energy), max_abs_force_eV_per_A=float(np.abs(forces).max()),
                          max_abs_stress_eV_per_A3=float(np.abs(stress).max()))))


if __name__ == "__main__":
    main()
