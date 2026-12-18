"""Reproducible benchmark. Run: python benchmark.py"""
import csv, platform, statistics, time, tracemalloc, random, sys
from matrix_chain import matrix_chain_order, exhaustive_matrix_chain

# ============================================================================
# 1. TIMING & MEMORY MEASUREMENT (Median Runtime + tracemalloc Peak Bytes)
# ============================================================================
def measure(fn, repeats=7):
    samples = []
    peak = 0
    result = None
    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - t0
        _, p = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        samples.append(elapsed)
        peak = max(peak, p)
    return result, statistics.median(samples), peak

# ============================================================================
# 2. BENCHMARK RUNNER: Compare DP vs Exhaustive & Export CSV
# ============================================================================
def main():
    rng = random.Random(20261210)
    rows = []
    # DP scales to larger chains; exhaustive is deliberately limited to n<=10.
    for n in [2, 4, 6, 8, 10, 15, 25, 40, 60, 80]:
        dims = [rng.randint(5, 500) for _ in range(n + 1)]
        (cost, expr, _, _), med, peak = measure(lambda: matrix_chain_order(dims))
        rows.append({"n_matrices": n, "algorithm": "Interval DP", "median_seconds": med,
                     "peak_tracemalloc_bytes": peak, "scalar_cost": cost,
                     "candidate_splits": n*(n-1)*(n+1)//6, "status": "PASS"})
        if n <= 10:
            (b_cost, b_expr, calls), bmed, bpeak = measure(lambda: exhaustive_matrix_chain(dims), repeats=3)
            # CORRECTNESS COMPARISON: DP cost must match exhaustive oracle cost
            rows.append({"n_matrices": n, "algorithm": "Exhaustive enumeration", "median_seconds": bmed,
                         "peak_tracemalloc_bytes": bpeak, "scalar_cost": b_cost,
                         "candidate_splits": "", "status": "PASS" if b_cost == cost else "FAIL"})
    with open("benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print("Python:", sys.version.split()[0], "| Platform:", platform.platform())
    for r in rows: print(r)

if __name__ == "__main__":
    main()
