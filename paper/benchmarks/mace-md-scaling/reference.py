"""Verify periodic repetition and build a full initial-frame reference from original FP64 MACE."""
import argparse
from pathlib import Path

import numpy as np
from ase.io import read
from mace.calculators import MACECalculator
from scipy.spatial import cKDTree


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("water5184", "sto5000"))
    p.add_argument("size", choices=("small", "medium"))
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    inputs = Path("checkout/paper/benchmarks/lammps/inputs")

    def atoms(label):
        return read(inputs / (label + ".data"), format="lammps-data", atom_style="atomic", units="metal")

    big = atoms(args.case)
    small = atoms({"water5184": "water648", "sto5000": "sto625"}[args.case])
    lengths = small.cell.diagonal()
    np.testing.assert_allclose(big.cell.array, small.cell.array * 2, atol=1e-10, rtol=0)
    tree = cKDTree(np.remainder(small.positions, lengths), boxsize=lengths)
    distances, indices = tree.query(np.remainder(big.positions, lengths))
    if distances.max() >= 1e-9:
        raise ValueError("The full input does not repeat this periodic cell")
    np.testing.assert_array_equal(small.numbers[indices], big.numbers)
    np.testing.assert_array_equal(np.bincount(indices), np.full(len(small), 8))
    small.calc = MACECalculator(model_paths=str(args.checkpoint), device="cpu", default_dtype="float64")
    energy = small.get_potential_energy() * 8
    forces = small.get_forces()[indices]
    stress = small.get_stress()
    if not all(np.isfinite(value).all() for value in (energy, forces, stress)):
        raise ValueError("Nonfinite original MACE reference")
    np.savez(f"ref-{args.case}-{args.size}.npz", e=energy, f=forces, s=stress)


if __name__ == "__main__":
    main()
