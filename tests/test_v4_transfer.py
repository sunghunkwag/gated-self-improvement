import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rsi_v2 import substrate as S
from rsi_v2.tasks import PublicTask, ImproverTask
from rsi_v4 import solver
from rsi_v4.solve_task import predict


class TransferTests(unittest.TestCase):
    def test_inverse_roundtrip(self):
        for op, inv in solver.INVERSE.items():
            for values in ([], [0, 255, 128], list(range(24))):
                self.assertEqual(inv(S.PRIMS[op](values)), values, op)

    def test_hidden_mismatch_cannot_supply_a_fragment(self):
        task = ImproverTask({"train": [([7, 1], [2, 8]), ([4, 9], [10, 5])],
                             "test": [([1, 2], [200])]})
        library, gate = solver.train([task], [task], 3000, S.Meter(9000), S.Meter(1000))
        self.assertEqual(library, ())
        self.assertEqual(gate["proposed"], 0)
        self.assertFalse(gate["accepted"])

    def test_budget_charges_include_backwards_search_and_verification(self):
        public = PublicTask([([1, 2], [99, 67, 202]), ([4], [203])])
        meter = S.Meter(64)
        start = S.EXEC.n
        self.assertIsNone(solver.solve(public, (), meter))
        self.assertEqual(meter.spent, 64)
        self.assertEqual(S.EXEC.n - start, meter.spent)

    def test_predict_and_check_all_examples(self):
        result = predict({"examples": [[[1, 2], [3, 2]], [[4, 8], [9, 5]]],
                          "inputs": [[255, 0, 5]]}, 3000)
        self.assertEqual(result["outputs"], [[6, 1, 0]])
        impossible = PublicTask([([1], [1]), ([1], [2])])
        self.assertIsNone(solver.solve(impossible, (), S.Meter(200)))

    def test_empty_program_and_bad_input(self):
        self.assertEqual(predict({"examples": [[[1], [1]]], "inputs": [[]]}, 100)["outputs"], [[]])
        with self.assertRaises(ValueError):
            predict({"examples": [[[256], [1]]]}, 100)
