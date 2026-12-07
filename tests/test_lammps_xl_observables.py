"""Check pair energy and all six configurational pressures against LAMMPS on every step."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("xl_lammps_runner", ROOT / "lammps" / "run.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@unittest.skipUnless(all(os.environ.get(key) for key in ("MACE_XL_LMP", "MACE_XL_COMPACT", "MACE_XL_MODULES")),
                     "set MACE_XL_LMP, MACE_XL_COMPACT and MACE_XL_MODULES for the native CUDA test")
class TestPairObservables(unittest.TestCase):
    def test_sampled_tallies(self):
        lmp = Path(os.environ["MACE_XL_LMP"]).resolve()
        model = Path(os.environ["MACE_XL_COMPACT"]).resolve()
        modules = Path(os.environ["MACE_XL_MODULES"]).resolve()
        self.assertTrue(runner.has_pair_sampler(lmp))
        for case in ("cu", "au-water"):
            paths = runner.modules_for(modules, model, "C", case == "cu")
            for ensemble in ("nve", "npt"):
                with self.subTest(case=case, ensemble=ensemble), TemporaryDirectory() as work:
                    script = runner.input_text(case, model, paths, ensemble=ensemble, sampler="pair")
                    columns = " ".join(f"c_cfg[{i}]" for i in range(1, 7))
                    collected = " ".join(f"f_sample[{i}]" for i in range(1, 8))
                    script = script.split("thermo 1000000")[0] + f"""thermo_style custom step pe {columns} {collected}
thermo_modify norm no format float %.17g
thermo 1
run 32
unfix sample
fix sample all xl/pair/observables
run 3
clear
"""
                    path = Path(work) / "in.md"
                    path.write_text(script)
                    env = dict(os.environ, MLIP_LMP_FLAT_EDGE_REFRESH=str(int(ensemble == "nve")))
                    cmd = [lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
                           "neigh", "half", "newton", "on", "-in", path, "-log", "none"]
                    result = subprocess.run(cmd, cwd=work, env=env, text=True,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    self.assertEqual(result.returncode, 0, result.stdout[-3000:])
                    rows = [np.fromstring(line, sep=" ") for line in result.stdout.splitlines()
                            if re.fullmatch(r"\s*\d+(?:\s+[-+.\deE]+){14}\s*", line)]
                    np.testing.assert_array_equal([r[0] for r in rows], [*range(33), *range(32, 36)])
                    values = np.stack(rows)
                    self.assertTrue(np.isfinite(values).all())
                    np.testing.assert_allclose(values[:, 1:8], values[:, 8:15], atol=1e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
