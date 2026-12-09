# Deviations from Kim (2026)

Written on 9 Dec 2026 **before any Kaggle result existed**, so this list is not shaped by the outcome. Additions after the run are marked "(added after run)".

## What the replication package does and does not give us
- It contains the exact prompt templates, configs (model revision, decoding, benchmark versions, timeouts), and per-candidate outcomes for all 6 models.
- It does **not** contain inference code, the evaluation adapter, or any model response or candidate source code ("complete model-response wrappers … excluded", package README).
- So a revision-only run on the authors' own failing candidates (plan "Mode B") is impossible. We generate our own initial candidates (plan "Mode A") and rebuild the pipeline from the paper's text and the package configs (`scripts/kim_pipeline.py`).
- Consequence: our failing candidates are not the same programs as the paper's. The comparison is at the level of rates, not candidate by candidate.

## Setup differences
| Item | Paper (package configs) | Ours | Expected effect |
|---|---|---|---|
| GPU | 2 × RTX 4090 | Kaggle 2 × T4 | none on its own |
| Precision | bfloat16 | float16 (T4 has no bf16) | can change a few greedy tokens → a few different candidates |
| vLLM | 0.26.0, `VLLM_BATCH_INVARIANT=1` | latest pip vLLM on Kaggle (version in `env.txt`), batch invariance not set; 32 concurrent requests | small run-to-run nondeterminism possible |
| Server config | TP 2, 16,384 context | TP 2, 16,384 first; fallbacks only if it won't start (used config in `logs/server_config.txt`) | none unless a fallback was used |
| Benchmarks | HumanEval+, MBPP+, BigCodeBench-Instruct | HumanEval+ and MBPP+ only | far fewer failures (paper: 89 for this model on these two vs 749 overall), so lower statistical power |
| Python for evaluation | 3.12 | Kaggle's Python (in `env.txt`) | minor |
| Evaluator | EvalPlus 0.3.1 via the authors' "self-refinement-isolated-v4" adapter in a bubblewrap sandbox | EvalPlus 0.3.1 `check_correctness` directly, no extra sandbox | see the next table |
| Timeouts | primary 10 s; deferred confirmation at 1.5× with per-task overrides | EvalPlus limits (min 1.0 s, 4× ground-truth time), one immediate rerun at 1.5×; no per-task overrides | a few timeouts may resolve differently |

## What actually ran (added after run, from `env.txt` and `logs/server_config.txt`)
- 2 × Tesla T4 (15,360 MiB each), driver 580.178.04; Python 3.13.16; vLLM 0.35.0; torch 2.14.0+cu130; EvalPlus 0.3.1; openai 2.54.0.
- Server started with the paper's settings on the first try: tensor parallel 2, 16,384-token context, `--dtype half`, model revision `c03e6d35…`. No fallback config was used.
- Wall clock: HumanEval+ 479 s, MBPP+ 1,053 s. No errors in any log. 0 malformed first attempts; 2 MBPP+ first attempts unresolved (timeouts), excluded.
- 2 HumanEval+ first-failure records were long enough to be truncated by the cap in point 4 below.

## Points where we had to guess (marked ASSUMPTION in the code)
1. **Task specification** = the dataset's `prompt` field (HumanEval+: signature + docstring; MBPP+: docstring with an example assert). The paper does not print the exact text.
2. **Import lines.** We put the task prompt's top-level imports (e.g. `from typing import List`) in front of the candidate at execution time only. Evidence: the package's first-failure records contain **0** missing-import NameErrors among 542 HumanEval+/MBPP+ failures across 6 models, while our laptop dry run without this step failed 4 of 5 tasks on exactly that error. Code-relation labels still use the model's unmodified code.
3. **First-failure record text.** Same fields and order as the package's `first_failure_feedback` (Suite, Input index, Result, Message, Input, Expected, Actual, Exception, Candidate traceback). The traceback comes from our own probe process, so its file names and line numbers differ from the authors' worker. For wrong-output failures we print a short fixed traceback instead of the authors' worker frame.
4. **Long failure records (added during the run, before any result was read).** Each line of the first-failure record is capped at 1,000 characters (and the whole record at 6,000) with a "[truncated; N characters in total]" marker. Reason: the first Kaggle run stopped when one EvalPlus stress input produced a 13.8-million-character prompt, far beyond the 16,384-token context. The longest record in the paper's package is 1,063 characters, so no case the paper shows is changed by this cap; how the authors handled such inputs is not documented.
5. **Code extraction.** Paper §3.4.1 rule (exactly one complete, non-empty fence labelled `python` or unlabelled). We also accept the label `py`.
6. **AST comparison.** `ast.dump` equality on CRLF-normalised source; the paper says "labeled AST" without giving the exact procedure.
7. **Chat template.** One user message, no system message, through vLLM's OpenAI-compatible chat endpoint, which applies the model's chat template (the package says `chat-template-token-ids`).

## Not reproduced (out of scope)
- RQ1 failure-recognition and action-selection classification calls; RQ2; RQ4 turns 2–4; the "all failures" setting (BigCodeBench only); the other 5 models.
