"""
Matrix Chain Multiplication: interval DP + exhaustive baseline.

Input representation:
    dims = [p0, p1, ..., pn]
represents matrices A1(p0 x p1), ..., An(p[n-1] x pn).

The objective minimizes scalar multiplications, not wall-clock matrix
multiplication time. Python integers avoid arithmetic overflow.
"""
from functools import lru_cache
import argparse
import json
import sys

# ============================================================================
# 1. INPUT VALIDATION (Dimensions)
# ============================================================================
def validate_dimensions(dims):
    if not isinstance(dims, (list, tuple)):
        raise TypeError("dimensions must be a list or tuple of integers")
    if len(dims) < 2:
        raise ValueError("at least one matrix is required (two dimensions)")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in dims):
        raise TypeError("all dimensions must be integers")
    if any(x <= 0 for x in dims):
        raise ValueError("all dimensions must be positive")
    return len(dims) - 1

# ============================================================================
# 2. PRIMARY SOLVER: Bottom-Up Interval DP (Cost, Split Table & Reconstruction)
# ============================================================================
def matrix_chain_order(dims):
    """Return (minimum_cost, parenthesization, split_table, dp_table)."""
    n = validate_dimensions(dims)
    cost = [[0] * n for _ in range(n)]
    split = [[None] * n for _ in range(n)]

    # Invariant: cost[i][j] is the minimum cost for Ai ... Aj (0-based).
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best = float("inf")
            best_k = None
            for k in range(i, j):
                # COST CALCULATION: left subchain + right subchain + merge cost
                candidate = (cost[i][k] + cost[k + 1][j]
                             + dims[i] * dims[k + 1] * dims[j + 1])
                # COMPARISON: keep cheapest split found so far
                if candidate < best:
                    best, best_k = candidate, k
            cost[i][j] = best
            # SPLIT STORAGE: record winning split index k for reconstruction
            split[i][j] = best_k

    # RECONSTRUCTION: build parenthesized string from split table
    def build(i, j):
        if i == j:
            return f"A{i + 1}"
        k = split[i][j]
        return f"({build(i, k)} × {build(k + 1, j)})"

    return cost[0][n - 1], build(0, n - 1), split, cost

# ============================================================================
# 3. BASELINE ORACLE: Exhaustive Enumeration (Catalan Growth, Small n Only)
# ============================================================================
def exhaustive_matrix_chain(dims):
    """Literal exhaustive baseline: recursively enumerate all parenthesizations.
    Intended only for small chains. Returns (minimum_cost, expression, tree_count).
    """
    n = validate_dimensions(dims)
    tree_count = 0

    def solve(i, j):
        nonlocal tree_count
        if i == j:
            return 0, f"A{i + 1}"
        best_cost = float("inf")
        best_expr = None
        for k in range(i, j):
            left_cost, left_expr = solve(i, k)
            right_cost, right_expr = solve(k + 1, j)
            tree_count += 1
            candidate = (left_cost + right_cost
                         + dims[i] * dims[k + 1] * dims[j + 1])
            if candidate < best_cost:
                best_cost = candidate
                best_expr = f"({left_expr} × {right_expr})"
        return best_cost, best_expr

    cost, expr = solve(0, n - 1)
    return cost, expr, tree_count

# ============================================================================
# 4. INDEPENDENT VERIFIER: Expression Parser & Cost Recount
# ============================================================================
def evaluate_parenthesization(expr, dims):
    """Parse generated A1/A2/... expression and independently count cost."""
    validate_dimensions(dims)
    pos = 0
    n = len(dims) - 1

    def parse():
        nonlocal pos
        while pos < len(expr) and expr[pos].isspace():
            pos += 1
        if pos >= len(expr):
            raise ValueError("unexpected end of expression")
        if expr[pos] == 'A':
            pos += 1
            start = pos
            while pos < len(expr) and expr[pos].isdigit():
                pos += 1
            if start == pos:
                raise ValueError("matrix index missing")
            idx = int(expr[start:pos])
            if not 1 <= idx <= n:
                raise ValueError("matrix index out of range")
            return dims[idx - 1], dims[idx], 0, [idx]
        while pos < len(expr) and expr[pos].isspace():
            pos += 1
        if expr[pos] != '(':
            raise ValueError(f"unexpected token at position {pos}")
        pos += 1
        lr, lc, lcost, lorder = parse()
        while pos < len(expr) and expr[pos].isspace():
            pos += 1
        if pos >= len(expr) or expr[pos] != '×':
            raise ValueError("expected multiplication sign")
        pos += 1
        rr, rc, rcost, rorder = parse()
        while pos < len(expr) and expr[pos].isspace():
            pos += 1
        if pos >= len(expr) or expr[pos] != ')':
            raise ValueError("expected closing parenthesis")
        pos += 1
        if lc != rr:
            raise ValueError("incompatible intermediate dimensions")
        return lr, rc, lcost + rcost + lr * lc * rc, lorder + rorder

    rows, cols, total, order = parse()
    if pos != len(expr):
        raise ValueError("trailing characters")
    if order != list(range(1, n + 1)):
        raise ValueError("parenthesization must use each matrix once, in order")
    return total, (rows, cols)

# ============================================================================
# 5. ACTUAL MATRIX VALIDATION & OPTIMAL-ORDER MULTIPLICATION
# ============================================================================
def _is_real_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float))

def validate_matrices(matrices):
    """Validate a chain of 2D numeric matrices and return their dimension chain."""
    if not isinstance(matrices, (list, tuple)) or len(matrices) == 0:
        raise ValueError("at least one matrix is required")
    dims = []
    for idx, matrix in enumerate(matrices):
        if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
            raise ValueError(f"matrix A{idx + 1} must be a non-empty 2D sequence")
        first_row = matrix[0]
        if not isinstance(first_row, (list, tuple)) or len(first_row) == 0:
            raise ValueError(f"matrix A{idx + 1} rows must be non-empty")
        cols = len(first_row)
        for row in matrix:
            if not isinstance(row, (list, tuple)) or len(row) != cols:
                raise ValueError(f"matrix A{idx + 1} must be rectangular")
            if any(not _is_real_number(val) for val in row):
                raise TypeError(f"matrix A{idx + 1} must contain only numbers")
        rows = len(matrix)
        if idx == 0:
            dims.append(rows)
        elif rows != dims[-1]:
            raise ValueError(
                f"incompatible dimensions between A{idx} ({dims[-1]} cols) "
                f"and A{idx + 1} ({rows} rows)"
            )
        dims.append(cols)
    return dims

def multiply_two_matrices(left, right):
    """Multiply two compatible 2D matrices and return a new 2D list."""
    rows_l, cols_l = len(left), len(left[0])
    rows_r, cols_r = len(right), len(right[0])
    if cols_l != rows_r:
        raise ValueError(f"incompatible matrix shapes: ({rows_l}x{cols_l}) and ({rows_r}x{cols_r})")
    # Transpose right columns once for cleaner inner-product accumulation.
    right_cols = [[right[r][c] for r in range(rows_r)] for c in range(cols_r)]
    return [
        [sum(row[k] * col[k] for k in range(cols_l)) for col in right_cols]
        for row in left
    ]

def multiply_matrix_chain(matrices):
    """Multiply actual matrices using the optimal DP parenthesization.

    Returns (product_matrix, min_scalar_multiplications, optimal_order).
    """
    dims = validate_matrices(matrices)
    min_cost, order, split, _ = matrix_chain_order(dims)

    def multiply_subchain(i, j):
        if i == j:
            return [list(row) for row in matrices[i]]
        # Follow DP split table to multiply subchains in optimal order
        k = split[i][j]
        left = multiply_subchain(i, k)
        right = multiply_subchain(k + 1, j)
        return multiply_two_matrices(left, right)

    product = multiply_subchain(0, len(matrices) - 1)
    return product, min_cost, order

# ============================================================================
# 6. CLI & INTERACTIVE INPUT ENTRYPOINT
# ============================================================================
def _format_matrix(matrix):
    return "\n".join("  [" + ", ".join(str(v) for v in row) + "]" for row in matrix)

def _parse_number(token):
    try:
        return int(token)
    except ValueError:
        return float(token)

def _read_interactive_matrices():
    n = int(input("Enter number of matrices: ").strip())
    if n < 1:
        raise ValueError("at least one matrix is required")
    matrices = []
    for idx in range(n):
        shape_str = input(f"Enter rows and cols for A{idx + 1} (e.g. '2 3'): ").strip()
        parts = shape_str.replace("x", " ").replace("×", " ").split()
        if len(parts) != 2:
            raise ValueError("expected two integers for rows and cols")
        rows, cols = int(parts[0]), int(parts[1])
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive")
        print(f"Enter {rows} row(s) for A{idx + 1} ({cols} space-separated numbers per row):")
        mat = []
        for r in range(rows):
            vals = input(f"  Row {r + 1}: ").strip().split()
            if len(vals) != cols:
                raise ValueError(f"expected {cols} values in row {r + 1}")
            mat.append([_parse_number(v) for v in vals])
        matrices.append(mat)
    return matrices

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Matrix Chain Multiplication: optimal parenthesization and actual multiplication."
    )
    parser.add_argument(
        "dims",
        nargs="*",
        type=int,
        help="Optional chain dimensions p0 p1 ... pn (e.g. 30 35 15 5 10 20 25).",
    )
    parser.add_argument(
        "--matrices",
        type=str,
        help="JSON list of 2D matrices to multiply, e.g. '[[[1,2],[3,4]], [[5,6],[7,8]]]'.",
    )
    parser.add_argument(
        "--matrices-file",
        type=str,
        help="Path to a JSON file containing a list of 2D matrices to multiply.",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Interactively enter matrices in the terminal and compute their product.",
    )
    args = parser.parse_args(argv)

    mode_count = sum([
        bool(args.dims),
        args.matrices is not None,
        args.matrices_file is not None,
        args.interactive,
    ])
    if mode_count > 1:
        parser.error("provide only one input mode: positional dims, --matrices, --matrices-file, or --interactive")

    matrices = None
    if args.interactive:
        matrices = _read_interactive_matrices()
    elif args.matrices is not None:
        matrices = json.loads(args.matrices)
    elif args.matrices_file is not None:
        with open(args.matrices_file, "r", encoding="utf-8") as f:
            matrices = json.load(f)

    if matrices is not None:
        product, cost, order = multiply_matrix_chain(matrices)
        print("Minimum scalar multiplications:", cost)
        print("Optimal order:", order)
        print("Result matrix:")
        print(_format_matrix(product))
        return

    dims = args.dims if args.dims else [30, 35, 15, 5, 10, 20, 25]
    cost, order, _, _ = matrix_chain_order(dims)
    print("Minimum scalar multiplications:", cost)
    print("Optimal order:", order)
    print("Independent evaluation:", evaluate_parenthesization(order, dims))

if __name__ == "__main__":
    main(sys.argv[1:])
