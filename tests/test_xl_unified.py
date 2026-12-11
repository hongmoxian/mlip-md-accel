"""Contract checks for independently selectable Medium kernels."""

from copy import deepcopy
import json
import os
from pathlib import Path
import unittest

from mace_md_lab.xl_unified import sources


@unittest.skipUnless(os.environ.get("MACE_XL_MEDIUM_COMPACT"), "supply a qualified Medium compact export")
class UnifiedCodegenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contracts = json.loads(Path(os.environ["MACE_XL_MEDIUM_COMPACT"]).read_text())["execution_contracts"]

    def test_independent_r1_switches_and_receiver_ownership(self):
        for precision in ("float32", "float64"):
            with self.subTest(precision=precision):
                result = sources(self.contracts, 80, precision)
                for name in ("r1-edgewarp8", "r1-edgewarp8-l2", "r1-edgewarp8-reg", "r1-edgewarp8-l2-reg"):
                    body = result[name]
                    self.assertEqual(body.count("__ldcg(static_cast<const Scalar*>(source_args.output_adjoint)"),
                                     40 if "-l2" in name else 0)
                    self.assertEqual(body.count("Scalar local_src_"), 4 if "-reg" in name else 0)
                receiver = result["r1-receiver"]
                start = receiver.index("void symmetrix_factorized_reverse_fused_v2(")
                end = receiver.index('extern "C" __global__', start)
                self.assertFalse("source_values" in receiver[start:end])
                self.assertEqual(receiver.count("atomicAdd(source_adjoint + source*512LL"), 4)
                self.assertEqual(receiver.count("recv_grad["), 42)
                for name, source in result.items():
                    if name.startswith(("r0-", "r1-")):
                        self.assertEqual(source.count("mlip_xl_spline_rows_v1 = 1"), 1)

    def test_rejects_unqualified_coupling_program(self):
        bad = deepcopy(self.contracts)
        bad["R1"]["fingerprint"] = "unqualified"
        with self.assertRaises(ValueError):
            sources(bad)


if __name__ == "__main__":
    unittest.main()
