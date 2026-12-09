# Like-for-like check: only tasks the paper also retained for this model

## Initial status agreement, task by task

| Benchmark | Tasks in both | Same status | Paper PASS, ours FAIL | Paper FAIL, ours PASS | Ours only (paper excluded) |
|---|---|---|---|---|---|
| humaneval_plus | 161 | 147 (91.3%) | 11 | 3 | 2 |
| mbpp_plus | 345 | 315 (91.3%) | 21 | 9 | 32 |

## Repair on matched tasks (our runs, failures among tasks the paper retained)

| Scope | Condition | Initial pass % (ours / paper) | Failures | Repaired | Repair % of failures |
|---|---|---|---|---|---|
| humaneval_plus | status_only | 81.99 / 86.96 | 29 | 1 | 3.45 |
| humaneval_plus | first_failure | 81.99 / 86.96 | 29 | 4 | 13.79 |
| mbpp_plus | status_only | 76.81 / 80.29 | 80 | 13 | 16.25 |
| mbpp_plus | first_failure | 76.81 / 80.29 | 80 | 21 | 26.25 |
| humaneval_plus+mbpp_plus | status_only | 78.46 / 82.41 | 109 | 14 | 12.84 |
| humaneval_plus+mbpp_plus | first_failure | 78.46 / 82.41 | 109 | 25 | 22.94 |

| Scope | Repaired only with first failure | Only with status | Exact McNemar p |
|---|---|---|---|
| humaneval_plus | 3 | 0 | 0.2500 |
| mbpp_plus | 13 | 5 | 0.0963 |
| humaneval_plus+mbpp_plus | 16 | 5 | 0.0266 |
