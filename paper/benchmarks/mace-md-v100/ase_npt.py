"""Verify the installed no-XL ASE NPT command and time two steady-state windows."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.io import read, write
from ase.md.nose_hoover_chain import MTKNPT
from mace.calculators import MACECalculator
from mace_md_lab.portable.periodic import variable_cell_calculator


def errors(atoms, reference):
    frame = atoms.copy()
    frame.calc = reference
    return {
        "energy_eV_per_atom": abs(atoms.get_potential_energy() - frame.get_potential_energy()) / len(atoms),
        "forces_eV_per_A": float(np.max(np.abs(atoms.get_forces() - frame.get_forces()))),
        "stress_eV_per_A3": float(np.max(np.abs(atoms.get_stress() - frame.get_stress()))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    initial = read(args.data, format="lammps-data", atom_style="atomic", units="metal", sort_by_id=True)
    source, final = args.out / "initial.traj", args.out / "final.extxyz"
    write(source, initial)
    subprocess.run(["conservative-md", "--framework", "mace", "--model", args.model,
                    "--structure", source, "--ensemble", "npt", "--dt-fs", "0.5",
                    "--temperature-K", "300", "--pressure-GPa", "0.0001",
                    "--steps", str(args.steps), "--output", final], check=True)
    reference = MACECalculator(model_paths=str(args.model), device="cuda", default_dtype="float64")
    result = read(final)
    change = result.cell.array - initial.cell.array
    shear = np.max(np.abs(change - np.diag(np.diag(change))))
    if shear < 1e-8 or abs(result.get_volume() - initial.get_volume()) < 1e-8:
        raise ValueError("Expected changes in volume and shear")
    exported = errors(result, reference)
    # EXTXYZ rounds Cartesian coordinates and forces when the CLI serializes them.
    if any(not np.isfinite(v) or v > 2e-6 for v in exported.values()):
        raise ValueError(f"Serialized CLI frame disagrees with MACE: {exported}")
    exact, timings = [], []
    for window in range(3):
        atoms = initial.copy()
        with variable_cell_calculator("mace", args.model, atoms) as calculator:
            atoms.calc = calculator
            dynamics = MTKNPT(atoms, timestep=0.5 * units.fs, temperature_K=300.,
                              pressure_au=1e-4 * units.GPa, tdamp=50 * units.fs, pdamp=500 * units.fs)
            dynamics.run(16)
            torch.cuda.synchronize()
            start = perf_counter()
            n = 64 if window == 0 else args.steps
            dynamics.run(n)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if window:
                timings.append(1000 * elapsed / n)
                exact.append(errors(atoms, reference))
    if any(not np.isfinite(v) or v > 1e-8 for sample in exact for v in sample.values()):
        raise ValueError(f"Full-precision trajectory disagrees with MACE: {exact}")
    report = dict(steps=args.steps, atoms=len(initial), ms_per_step=timings,
                  median_ms=float(np.median(timings)), reference_full_precision=exact,
                  reference_cli_extxyz=exported, volume_initial_A3=initial.get_volume(),
                  volume_final_A3=result.get_volume(), maximum_cell_shear_change_A=float(shear))
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
