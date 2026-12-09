# Ours vs paper (Qwen2.5-Coder-7B-Instruct, base revision prompt)

Paper column: computed from the authors' replication package for the same model and benchmark (`paper_reference_subset.csv`). Ours: our runs on Kaggle. Cells exist only for finished runs.

| Benchmark | Condition | Metric | Paper | Ours | Δ (pp) | Ours inside paper CI? |
|---|---|---|---|---|---|---|
| humaneval_plus | status_only | Initial pass rate % | 86.96 | 80.98 | -5.98 |  |
| humaneval_plus | status_only | Initial failures (n) | 21 | 31 |  |  |
| humaneval_plus | status_only | Code-identical revisions % of failures | 76.19 | 58.06 | -18.13 |  |
| humaneval_plus | status_only | Repair % of failures | 4.76 (CI 0.0-14.3) | 6.45 | +1.69 | yes |
| humaneval_plus | status_only | Pass-rate gain (pp) | 0.62 | 1.23 | +0.61 |  |
| humaneval_plus | first_failure | Initial pass rate % | 86.96 | 80.98 | -5.98 |  |
| humaneval_plus | first_failure | Initial failures (n) | 21 | 31 |  |  |
| humaneval_plus | first_failure | Code-identical revisions % of failures | 52.38 | 45.16 | -7.22 |  |
| humaneval_plus | first_failure | Repair % of failures | 14.29 (CI 0.0-28.6) | 16.13 | +1.84 | yes |
| humaneval_plus | first_failure | Pass-rate gain (pp) | 1.86 | 3.07 | +1.21 |  |
| mbpp_plus | status_only | Initial pass rate % | 80.29 | 72.0 | -8.29 |  |
| mbpp_plus | status_only | Initial failures (n) | 68 | 105 |  |  |
| mbpp_plus | status_only | Code-identical revisions % of failures | 77.94 | 58.1 | -19.84 |  |
| mbpp_plus | status_only | Repair % of failures | 11.76 (CI 4.4-20.6) | 14.29 | +2.53 | yes |
| mbpp_plus | status_only | Pass-rate gain (pp) | 2.32 | 4.0 | +1.68 |  |
| mbpp_plus | first_failure | Initial pass rate % | 80.29 | 72.0 | -8.29 |  |
| mbpp_plus | first_failure | Initial failures (n) | 68 | 105 |  |  |
| mbpp_plus | first_failure | Code-identical revisions % of failures | 47.06 | 39.05 | -8.01 |  |
| mbpp_plus | first_failure | Repair % of failures | 14.71 (CI 7.4-23.5) | 22.86 | +8.15 | yes |
| mbpp_plus | first_failure | Pass-rate gain (pp) | 2.9 | 6.4 | +3.50 |  |
| humaneval_plus+mbpp_plus | status_only | Initial pass rate % | 82.41 | 74.72 | -7.69 |  |
| humaneval_plus+mbpp_plus | status_only | Initial failures (n) | 89 | 136 |  |  |
| humaneval_plus+mbpp_plus | status_only | Code-identical revisions % of failures | 77.53 | 58.09 | -19.44 |  |
| humaneval_plus+mbpp_plus | status_only | Repair % of failures | 10.11 (CI 4.5-16.9) | 12.5 | +2.39 | yes |
| humaneval_plus+mbpp_plus | status_only | Pass-rate gain (pp) | 1.78 | 3.16 | +1.38 |  |
| humaneval_plus+mbpp_plus | first_failure | Initial pass rate % | 82.41 | 74.72 | -7.69 |  |
| humaneval_plus+mbpp_plus | first_failure | Initial failures (n) | 89 | 136 |  |  |
| humaneval_plus+mbpp_plus | first_failure | Code-identical revisions % of failures | 48.31 | 40.44 | -7.87 |  |
| humaneval_plus+mbpp_plus | first_failure | Repair % of failures | 14.61 (CI 7.9-21.3) | 21.32 | +6.71 | no |
| humaneval_plus+mbpp_plus | first_failure | Pass-rate gain (pp) | 2.57 | 5.39 | +2.82 |  |

## Paired comparison: first failure vs status only (same failing candidates)

| Scope | Pairs | Repaired only with first failure | Repaired only with status | Exact McNemar p |
|---|---|---|---|---|
| humaneval_plus | 31 | 3 | 0 | 0.25 |
| mbpp_plus | 105 | 14 | 5 | 0.0636 |
| humaneval_plus+mbpp_plus | 136 | 17 | 5 | 0.0169 |
