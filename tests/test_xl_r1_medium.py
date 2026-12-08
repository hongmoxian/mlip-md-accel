"""Regression checks for the optional V100 vector R1 schedule."""
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

from mace_md_lab.xl_r1_medium import VECTOR_LAYOUT, VECTOR_PROGRAM, vector_edgewarp8_source


class MediumEdgewarp8Test(unittest.TestCase):
    def test_rejects_unsupported_target_and_program(self):
        for arch, source, contract in [
            (120, "using Scalar = double;", {}),
            (70, "using Scalar = float;", {}),
            (70, "using Scalar = double;", {"fingerprint": "other", "structure_fingerprint": VECTOR_LAYOUT}),
            (70, "using Scalar = double;", {"fingerprint": VECTOR_PROGRAM, "structure_fingerprint": "other"}),
        ]:
            with self.subTest(arch=arch, source=source, contract=contract), self.assertRaises(ValueError):
                vector_edgewarp8_source(source, contract, arch)

    @unittest.skipUnless(os.environ.get("MACE_XL_MEDIUM_COMPACT"), "supply an OFF23 or OMAT-0 Medium compact export")
    def test_generated_reverse_matches_measured_kernel(self):
        from symmetrix.mace_jit_codegen import render_jit_r1_cuda_module
        compact = json.loads(Path(os.environ["MACE_XL_MEDIUM_COMPACT"]).read_text())
        contract = compact["execution_contracts"]["R1"]
        generated = render_jit_r1_cuda_module(contract, 70, precision="float64")
        source = vector_edgewarp8_source(generated, contract, 70)
        # Digest of the FP64 XL 0.2.0 kernel used for the full-step OFF23/OMAT timings,
        # before the common spline-row patch is applied.
        self.assertEqual(sha256(source.encode()).hexdigest(),
                         "4f4fe51e9abfea0c0677d29f670968c9c3e2a267771dd858b85d33b3fc03d33e")
        with self.assertRaises(ValueError):
            vector_edgewarp8_source(generated.replace("source_values[512]", "source_values[513]"), contract, 70)
