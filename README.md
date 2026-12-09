# Reproduction: does showing the failing test help a 7B model repair its own code?

A reproducibility study of **J. Kim, "Inducing Code Change in LLM Self-Debugging: Effects on Program Repair"**, *AI* 2026, 7(10), 392 (doi:10.3390/ai7100392), RQ1 and RQ3 under the base revision prompt, for **Qwen2.5-Coder-7B-Instruct** on **HumanEval+** and **MBPP+**.

Part of a BTech minor project (MNIT Jaipur, AI & Data Engineering), Dec 2026.

## Result
With the authors' prompts and the same model, showing the first failing test repaired **21.3%** of failing programs vs **12.5%** with only "the tests failed" (136 failures; 17 vs 5 discordant pairs, exact McNemar p = 0.017). The direction matches the paper. Our first-attempt pass rate was 7.7 points lower than the paper's.
Full verdict and caveats: [`results/VERDICT.md`](results/VERDICT.md). Every difference from the original setup: [`results/deviations.md`](results/deviations.md).

![Repair by feedback type](figures/F1_repair_by_feedback.png)

## Layout
| Path | What |
|---|---|
| `scripts/kim_pipeline.py` | Generation → EvalPlus evaluation → two revision conditions (resumable JSONL) |
| `scripts/prompts/` | Listing 1 (from the paper) and the two revision templates (byte copies from the replication package) |
| `scripts/paper_subset.py` | The paper's own numbers for the same model and benchmarks, from the replication package |
| `scripts/analyze.py`, `scripts/matched_tasks.py` | Our summary, comparison with the paper, McNemar tests, like-for-like check |
| `scripts/make_figures.py` | Figures F1 and F2 |
| `scripts/make_notebook.py`, `kaggle/` | Self-contained Kaggle notebook (2 × T4, fp16) that ran the experiment |
| `scripts/make_colab.py`, `colab/` | Untested Colab variant (one T4, 8-bit model) |
| `kaggle_output/run2/` | Raw outputs of the reported run: every model call, logs, `env.txt` |
| `results/` | `VERDICT.md`, `comparison.md`, `matched_tasks.md`, `summary.csv`, `paper_reference_subset.csv`, `deviations.md` |

## Rerun
```bash
scripts/fetch_package.sh                                   # authors' package (not redistributed here)
python3 -I scripts/paper_subset.py package/replication_package results/paper_reference_subset.csv
python3 scripts/make_notebook.py                           # then run kaggle/kim2026_reproduction.ipynb on Kaggle (GPU T4 x2, internet on)
python3 -I scripts/analyze.py <outputs>/reproduction_kim2026
python3 -I scripts/matched_tasks.py package/replication_package <outputs>/reproduction_kim2026
python  -I scripts/make_figures.py <outputs>/reproduction_kim2026 figures   # needs matplotlib
```
Local pipeline test only (never reported): `scripts/kim_pipeline.py all --bench humaneval_plus --base-url http://localhost:11434/v1 --model qwen3:4b-instruct --limit 5 --out <scratch>`.

## Credit
Prompts, settings and reference data are from the authors' replication package (doi:10.6084/m9.figshare.33386944; code MIT, data CC BY 4.0). Benchmarks and evaluator: EvalPlus (Liu et al., NeurIPS 2023). The inference and evaluation pipeline here was rebuilt by us from the paper, because the package contains no inference code or model outputs.
