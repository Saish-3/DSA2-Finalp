# Matrix Chain Multiplication project

## Separate deliverables
- `algorithm_design.docx` — problem definition, input/output contract, assumptions, invariants, pseudocode, correctness and complexity.
- `matrix_chain.py` — validated interval-DP solver, literal exhaustive baseline, reconstruction and independent expression evaluator.
- `test_matrix_chain.py` — reproducible unit tests.
- `benchmark.py` — fixed-seed repeated benchmark.
- `benchmark_results.csv` and `benchmark_environment.txt` — measurements and environment.
- `benchmark_graph.png` and `memory_graph.png` — labelled plots.
- `final_report.pdf` — approximately 5–7 page report.
- `presentation.pptx` — four-slide summary.

## Run
Python 3.10+:
```bash
python -m unittest -v
python matrix_chain.py
python benchmark.py
```
Run `benchmark.py` from this directory.

## Input contract
Pass `dims = [p0, ..., pn]`, where each entry is a positive integer and Ai has shape `p[i-1] × p[i]`. At least one matrix is required. The solver returns the minimum scalar multiplication count and one optimal parenthesization. It does not multiply actual matrix values.

## Complexity and baseline
Interval DP: Θ(n³) time and Θ(n²) auxiliary space. Literal exhaustive parenthesization recursively enumerates Catalan-number many trees, C(n−1), so it is suitable only for small chains. It is included as the small-input oracle. The benchmark limits exhaustive cases to n≤10.

## Reproducibility
Fixed seed 20261210; 7 DP repetitions and 3 exhaustive repetitions; median elapsed time. Peak traced Python allocations use `tracemalloc`, not total process RSS. Results vary by machine and are observations, not complexity proofs.
