"""Check variable-cell XL reuse against an independent, freshly rebuilt XL graph."""
import os
from pathlib import Path
import unittest

import numpy as np
from ase.io import read


ROOT = Path(__file__).resolve().parents[1]
CONFIGURED = os.environ.get("MACE_XL_COMPACT") and os.environ.get("MACE_XL_MODULES")


@unittest.skipUnless(CONFIGURED, "set MACE_XL_COMPACT and MACE_XL_MODULES to a matching CUDA export")
class TestXLMovingCell(unittest.TestCase):
    def test_reuse_shear_wrap_and_rebuild(self):
        from mace_md_lab.portable.xl_md import cell_calculator, cli_backend, evaluator
        from mace_md_lab.xl_fixed_step import PreparedXL

        compact = Path(os.environ["MACE_XL_COMPACT"])
        modules = Path(os.environ["MACE_XL_MODULES"])
        for file in ("lammps/examples/cu.data", "paper/benchmarks/lammps/inputs/au-water.data"):
            with self.subTest(system=file), cli_backend():
                atoms = read(ROOT / file, format="lammps-data", atom_style="atomic", units="metal")
                start = atoms.cell.array.copy()
                reference, skin = evaluator(atoms, compact, modules)
                with cell_calculator(atoms, compact, modules) as calc:
                    atoms.calc = calc

                    def check():
                        fresh = PreparedXL(atoms, reference, skin)
                        e, f, s = fresh.evaluate(atoms.positions)
                        np.testing.assert_allclose(atoms.get_forces(), f, rtol=0, atol=1e-9)
                        np.testing.assert_allclose(atoms.get_potential_energy(), e, rtol=0, atol=1e-9)
                        np.testing.assert_allclose(atoms.get_stress(), s, rtol=0, atol=1e-11)
                        return calc.prepared.rebuilds

                    self.assertEqual(check(), 1)
                    # Both shear and dilation must reach the native graph and the virial normalization.
                    for step in range(1, 6):
                        transform = np.eye(3)
                        transform[0, 1] = 0.003 * step
                        transform[2, 2] += 0.002 * step
                        atoms.set_cell(start @ transform, scale_atoms=True)
                        atoms.positions[0, 2] += 0.001
                        self.assertEqual(check(), 1)
                    atoms.positions[0] += atoms.cell[0]
                    self.assertEqual(check(), 2)
                    # Many individually small contractions must accumulate against the last search.
                    for _ in range(24):
                        atoms.set_cell(atoms.cell.array * 0.99, scale_atoms=True)
                        last = check()
                        if last > 2:
                            break
                    self.assertGreater(last, 2)
                    atoms.calc = None
                del calc, reference


if __name__ == "__main__":
    unittest.main()
