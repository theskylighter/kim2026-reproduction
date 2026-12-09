# Verdict: Kim (2026) reproduction, Qwen2.5-Coder-7B-Instruct, HumanEval+ and MBPP+

**Run:** 9 Dec 2026, Kaggle 2 × T4, fp16, vLLM 0.35.0, EvalPlus 0.3.1, paper's server settings (tensor parallel 2, 16,384 context). Raw outputs: `kaggle_output/run2/`. Deviations: `deviations.md`.

## Verdict (using the success criteria fixed in the plan before running)
**Reproduced in direction, and significant on the two benchmarks combined.** Showing the model the first failing test repaired more of its failing programs than saying only "the tests failed", on both benchmarks. Our repair rates for each benchmark and condition fall inside the paper's 95% CIs, except the combined first-failure rate, which sits right at the upper edge. Our model's first-attempt pass rate is lower than the paper's (see caveat 1).

## Main numbers (all from our run unless marked "paper")
| | Status only | First failure shown | Paired test |
|---|---|---|---|
| HumanEval+ (31 failures) | 2 repaired (6.5%) | 5 repaired (16.1%) | 3 vs 0 discordant, p = 0.25 |
| MBPP+ (105 failures) | 15 repaired (14.3%) | 24 repaired (22.9%) | 14 vs 5, p = 0.064 |
| **Both (136 failures)** | **17 repaired (12.5%)** | **29 repaired (21.3%)** | **17 vs 5, exact McNemar p = 0.017** |
| Paper, same model and benchmarks (89 failures) | 9 (10.1%) | 13 (14.6%) | 7 vs 3, p ≈ 0.34 |

- **Unchanged code (the paper's key mechanism) also reproduces:** with status only, 60% of revisions returned the same code (including 3 comment- or format-only changes); with the first failure shown, 41% did (paper on the same subset: 78% → 48%; figure F2). Showing the failure makes the model actually change its code more often.
- **Like-for-like check** (only tasks the paper also kept for this model, `matched_tasks.md`): 12.8% → 22.9% repaired, 16 vs 5, p = 0.027. The conclusion does not depend on the extra tasks.

## Caveats (say these out loud)
1. **Lower first-attempt pass rate: 74.7% vs the paper's 82.4%.** Part of this is population: the paper dropped malformed or unresolved first attempts (keeping 161 + 345 tasks for this model), while we had none malformed and kept 163 + 375, including 27 hard tasks that fail. On the shared tasks the gap shrinks to 78.5% vs 82.4%, and pass/fail agrees task by task on 91% of tasks. The rest is plausibly fp16 vs bf16 and library versions; we have not proven the cause.
2. **We generated our own first attempts**, because the package contains no model outputs. So our failing programs are not the paper's; the comparison is at the level of rates.
3. **Small samples per benchmark.** Only the combined test is significant. The per-benchmark tests are not, and the paper's own numbers on this subset are not significant either.
4. **One model, two of the paper's three benchmarks.** BigCodeBench-Instruct, where most of the paper's effect sits (660 of this model's 749 failures), was not run.
5. **Rebuilt pipeline.** Seven documented guesses (task text, import lines, failure-record format, truncation of 2 huge records, code extraction, AST comparison, chat template).

## One-line version for the slide
"With the authors' prompts and the same 7B model, showing the first failing test repaired 21.3% of failing programs vs 12.5% with only a pass/fail signal (136 failures, p = 0.017). The direction matches the paper, though our first-attempt pass rate was 7.7 points lower."
