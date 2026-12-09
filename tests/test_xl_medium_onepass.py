"""Check dtype dispatch, model identity and the Medium one-pass code generator."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mace_md_lab.xl_medium_onepass import sources

run_file = Path(__file__).resolve().parents[1] / "lammps/run.py"
spec = importlib.util.spec_from_file_location("lammps_runner", run_file)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class MediumOnepassTest(unittest.TestCase):
    def test_runner_selects_compatible_native_path(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = directory / "model"
            model.write_bytes(b"export")
            for dtype in ("float32", "float64"):
                manifest = dict(schema=1, dtype=dtype, compact_sha256=sha256(model.read_bytes()).hexdigest(), modules={})
                for name in ("r0-onepass", "r1-edgewarp8-l2-reg", "r0-upstream", "r1-upstream", "m1-upstream"):
                    (directory / (name + ".cubin")).write_bytes(name.encode())
                    manifest["modules"][name] = {"cubin_sha256": sha256(name.encode()).hexdigest()}
                (directory / "medium-onepass.json").write_text(json.dumps(manifest))
                for route, r0 in (("A", "r0-upstream"), ("C", "r0-onepass")):
                    paths = runner.modules_for(directory, model, route, False)
                    self.assertEqual(paths["R0"].stem, r0)
                    script = runner.input_text("sto625", model, paths, precision=dtype)
                    self.assertIn(str(paths["R1"]), script)
                    if dtype == "float32":
                        self.assertIn("symmetrix/mace/float32/kk", script)
                        self.assertIn("mpi_message_passing streamed_edges direct profile speed", script)
                        self.assertIn("jit_r0_device_blocks_per_compute_unit 3", script)
                        self.assertIn("paper_speed_m1", script)
                    else:
                        self.assertIn("symmetrix/mace/kk", script)
                        self.assertIn("paper_speed_m1", script)
                (directory / "r1-edgewarp8-l2-reg.cubin").write_bytes(b"wrong module")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    runner.modules_for(directory, model, "C", False)
                other = directory / "other"
                other.write_bytes(b"different export")
                with self.assertRaisesRegex(ValueError, "different model"):
                    runner.modules_for(directory, other, "A", False)

    @unittest.skipUnless(os.environ.get("MACE_XL_MEDIUM_COMPACT"), "supply a qualified Medium compact export")
    def test_xl_generated_kernels(self):
        contracts = json.loads(Path(os.environ["MACE_XL_MEDIUM_COMPACT"]).read_text())["execution_contracts"]
        for arch in (70, 80):
            for precision, scalar in (("float32", "float"), ("float64", "double")):
                with self.subTest(arch=arch, precision=precision):
                    modules = sources(contracts, arch, precision)
                    forward = modules["r0-onepass"]
                    self.assertIn(f"using Scalar = {scalar};", forward)
                    self.assertIn("values[harmonic_count]", forward)
                    self.assertNotIn("receiver_channel_tile<", forward)
                    reverse = modules["r1-edgewarp8-l2-reg"]
                    self.assertEqual(reverse.count("__ldcg(static_cast<const Scalar*>(source_args.output_adjoint)"), 40)
                    for i in range(4):
                        self.assertIn(f"source_values[{i}*128 + channel] = local_src_{i};", reverse)
                    if precision == "float32":
                        # Identical generated R1 in the V100 and A100 FP32 NVE measurements.
                        self.assertEqual(sha256(reverse.encode()).hexdigest(),
                                         "9ec334b5046f79f52c2d2d2593a4eeb1e48c9c259116d26cce459132ff02ddf3")
