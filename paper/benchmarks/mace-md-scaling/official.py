"""Time standard ASE VelocityVerlet with FP64 MACE energy, forces and stress."""
import argparse
from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.io import read
from ase.md.verlet import VelocityVerlet
from mace.calculators import MACECalculator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data")
    p.add_argument("model")
    p.add_argument("phase", choices=("check", "time"))
    args = p.parse_args()
    atoms = read(args.data, format="lammps-data", atom_style="atomic", units="metal")
    atoms.calc = MACECalculator(model_paths=args.model, device="cuda", default_dtype="float64")

    def observe():
        return atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()

    if args.phase == "check":
        energy, forces, stress = observe()
        np.savez("start.npz", e=energy, f=forces, s=stress)
    else:
        dynamics = VelocityVerlet(atoms, 0.5 * units.fs)
        dynamics.attach(observe, interval=1)
        dynamics.run(16)
        torch.cuda.synchronize()
        start = perf_counter()
        dynamics.run(64)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000 / 64
        energy, forces, stress = observe()
        print("BENCH_MS", repr(elapsed), flush=True)
    if not all(np.isfinite(value).all() for value in (energy, forces, stress)):
        raise ValueError("Nonfinite final energy, forces or stress")


if __name__ == "__main__":
    main()
