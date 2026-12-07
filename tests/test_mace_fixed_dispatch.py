"""Regression checks for public MACE entry points and independent model state."""
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from ase.build import bulk
from mace_md_lab.portable.periodic import official_calculator, periodic_evaluator, variable_cell_calculator


class FixedMACEModels(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("MACE_SMALL_MODEL")
                         and os.getenv("MACE_MEDIUM_MODEL"), "requires both MP-0 checkpoints and CUDA")
    def test_renamed_weights_and_overlapping_evaluators(self):
        atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            runs = []
            for size in ("SMALL", "MEDIUM"):
                folder = Path(tmp) / size
                folder.mkdir()
                path = folder / "weights.model"
                path.symlink_to(Path(os.environ[f"MACE_{size}_MODEL"]).resolve())
                evaluate = stack.enter_context(periodic_evaluator("mace", path, atoms))
                reference = atoms.copy()
                reference.calc = official_calculator("mace", path)
                runs.append((evaluate, reference))
            for step in (0., 0.04, 0.30):
                positions = atoms.get_positions()
                positions[0, 0] += step
                for evaluate, reference in runs:
                    reference.positions = positions
                    energy, forces, stress = evaluate(positions)
                    np.testing.assert_allclose(energy, reference.get_potential_energy(), atol=1e-9, rtol=0.)
                    np.testing.assert_allclose(forces, reference.get_forces(), atol=1e-9, rtol=0.)
                    np.testing.assert_allclose(stress, reference.get_stress(), atol=1e-9, rtol=0.)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("MACE_SMALL_MODEL")
                         and os.getenv("MACE_MEDIUM_MODEL"), "requires both MP-0 checkpoints and CUDA")
    def test_stress_uses_current_volume_under_strain(self):
        for size in ("SMALL", "MEDIUM"):
            with self.subTest(size=size):
                path = os.environ[f"MACE_{size}_MODEL"]
                atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
                atoms.positions[0] += (0.025, -0.01, 0.013)
                cell = atoms.cell.array.copy()
                reference = atoms.copy()
                reference.calc = official_calculator("mace", path)
                with variable_cell_calculator("mace", path, atoms) as calc:
                    atoms.calc = calc
                    for strain in (np.eye(3), np.array([[1.04, 0.03, 0], [0., 0.98, 0.02], [0, 0, 1.01]])):
                        atoms.set_cell(cell @ strain, scale_atoms=True)
                        reference.set_cell(atoms.cell)
                        reference.positions = atoms.positions
                        np.testing.assert_allclose(atoms.get_potential_energy(), reference.get_potential_energy(), atol=1e-9, rtol=0.)
                        np.testing.assert_allclose(atoms.get_forces(), reference.get_forces(), atol=1e-9, rtol=0.)
                        np.testing.assert_allclose(atoms.get_stress(), reference.get_stress(), atol=1e-9, rtol=0.)
