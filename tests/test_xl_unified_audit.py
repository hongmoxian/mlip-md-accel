"""Reject stale-coordinate reruns even when force arrays look self-consistent."""

import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

spec = importlib.util.spec_from_file_location(
    "unified_ablation", Path(__file__).resolve().parents[1]/"lammps/ablate_unified.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is required for frozen-frame audit")
class FrozenFrameAuditTest(unittest.TestCase):
    def write_case(self, directory, *, stale=False, image_shift=0, force=0):
        directory.mkdir()
        dump, thermo = [],[]
        for step in (0,20,40):
            x = .2 if stale else .2 + step*.01
            dump.extend(["ITEM: TIMESTEP",str(step),"ITEM: NUMBER OF ATOMS","1",
                         "ITEM: BOX BOUNDS pp pp pp","0 10","0 10","0 10",
                         "ITEM: ATOMS id type x y z fx fy fz",
                         f"1 1 {x+image_shift} 1 1 {force} 0 0"])
            thermo.append(f"{step} 1 0 0 0 0 0 0 0")
        (directory/"frames.dump").write_text("\n".join(dump)+"\n")
        (directory/"output.log").write_text("\n".join(thermo)+"\n")

    def test_periodic_images_agree_and_stale_frames_fail(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name,kwargs in (("reference",{}),("periodic",dict(image_shift=10)),("stale",dict(stale=True))):
                self.write_case(root/name,**kwargs)
            self.assertTrue(runner.audit_error(root/"reference",root/"periodic",1)["passed"])
            with self.assertRaisesRegex(ValueError,"same coordinates"):
                runner.audit_error(root/"reference",root/"stale",1)

    def test_force_error_blocks_qualification(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_case(root/"reference")
            self.write_case(root/"candidate",force=.01)
            result = runner.audit_error(root/"reference",root/"candidate",1)
            self.assertFalse(result["passed"])
            self.assertEqual(result["force_max_eV_A"],.01)

    def test_nonfinite_force_or_thermo_cannot_pass(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_case(root/"reference")
            self.write_case(root/"bad_force",force=float("nan"))
            self.write_case(root/"bad_thermo")
            (root/"bad_thermo/output.log").write_text(
                "\n".join(f"{step} 1 0 0 nan 0 0 0 0" for step in (0,20,40))+"\n")
            for candidate in ("bad_force","bad_thermo"):
                with self.assertRaisesRegex(ValueError,"Non-finite"):
                    runner.audit_error(root/"reference",root/candidate,1)


if __name__ == "__main__":
    unittest.main()
