import io
import json
import unittest
from contextlib import redirect_stdout
from matrix_chain import (
    matrix_chain_order, exhaustive_matrix_chain,
    evaluate_parenthesization, validate_dimensions,
    validate_matrices, multiply_two_matrices, multiply_matrix_chain, main,
)

# ============================================================================
# UNIT TESTS: Correctness, Edge Cases, DP vs Exhaustive, Multiplication & CLI
# ============================================================================
class MatrixChainTests(unittest.TestCase):
    def test_classic_example(self):
        d = [30, 35, 15, 5, 10, 20, 25]
        cost, expr, _, _ = matrix_chain_order(d)
        self.assertEqual(cost, 15125)
        self.assertEqual(evaluate_parenthesization(expr, d)[0], cost)

    def test_single_matrix(self):
        self.assertEqual(matrix_chain_order([7, 9])[:2], (0, "A1"))

    def test_two_matrices(self):
        d = [10, 20, 30]
        cost, expr, _, _ = matrix_chain_order(d)
        self.assertEqual(cost, 6000)
        self.assertEqual(evaluate_parenthesization(expr, d)[0], 6000)

    def test_tie(self):
        d = [2, 2, 2, 2]
        cost, expr, _, _ = matrix_chain_order(d)
        self.assertEqual(cost, 16)
        self.assertEqual(evaluate_parenthesization(expr, d)[0], cost)

    # --- Compare DP against exhaustive baseline & invalid dimension checks ---
    def test_unbalanced(self):
        d = [2, 1000, 3, 1000, 2]
        dp = matrix_chain_order(d)[0]
        brute = exhaustive_matrix_chain(d)[0]
        self.assertEqual(dp, brute)

    def test_invalid(self):
        for d in ([], [5], [2, 0, 3], [2, -1], [2, 3.5], [True, 2]):
            with self.assertRaises((TypeError, ValueError)):
                validate_dimensions(d)

    def test_dp_matches_exhaustive_small(self):
        cases = [[5, 4, 6, 2], [8, 2, 9, 3, 7], [3, 8, 2, 5, 4, 6]]
        for d in cases:
            self.assertEqual(matrix_chain_order(d)[0], exhaustive_matrix_chain(d)[0])

    # --- Actual matrix multiplication, matrix validation & CLI mode tests ---
    def test_multiply_single_and_chain(self):
        a1 = [[1, 2, 3], [4, 5, 6]]
        single_prod, single_cost, single_order = multiply_matrix_chain([a1])
        self.assertEqual(single_prod, a1)
        self.assertEqual(single_cost, 0)
        self.assertEqual(single_order, "A1")

        a2 = [[7, 8], [9, 10], [11, 12]]
        a3 = [[1, 0, 2], [0, 1, 3]]
        a4 = [[2], [-1], [3]]
        chain = [a1, a2, a3, a4]
        product, cost, order = multiply_matrix_chain(chain)

        naive = chain[0]
        for nxt in chain[1:]:
            naive = multiply_two_matrices(naive, nxt)
        self.assertEqual(product, naive)
        self.assertEqual(evaluate_parenthesization(order, [2, 3, 2, 3, 1])[0], cost)

    def test_invalid_matrices(self):
        invalid_cases = [
            [],
            [[]],
            [[[]]],
            [[[1, 2], [3]]],                 # ragged rows
            [[[1, 2]], [[3, 4], [5, 6], [7, 8]]],  # 1x2 followed by 3x2
            [[[True, 1]]],                    # boolean entry
            [[["x", 1]]],                     # non-numeric entry
        ]
        for bad in invalid_cases:
            with self.assertRaises((TypeError, ValueError)):
                validate_matrices(bad)

    def test_cli_modes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["10", "20", "30"])
        self.assertIn("6000", buf.getvalue())

        matrices = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--matrices", json.dumps(matrices)])
        out = buf.getvalue()
        self.assertIn("Minimum scalar multiplications: 8", out)
        self.assertIn("[19, 22]", out)
        self.assertIn("[43, 50]", out)

if __name__ == "__main__":
    unittest.main()
