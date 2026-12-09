"""Figures for the report/slides from summary.csv (ours) and
paper_reference_subset.csv (paper, same model and benchmarks).

Usage: python -I make_figures.py <our output dir> <figures dir>
F1_repair_by_feedback.png   repair % of initial failures, paper vs ours, 95% CI
F2_source_relation.png      what the revision did: identical code / code change / other
"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, figdir = Path(sys.argv[1]), Path(sys.argv[2])
figdir.mkdir(parents=True, exist_ok=True)
ours = {(r["scope"], r["condition"]): r for r in csv.DictReader(open(out / "results/summary.csv"))}
paper = {(r["scope"], r["condition"]): r for r in csv.DictReader(open(out / "results/paper_reference_subset.csv"))}

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
TEXT, TEXT2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
COND = [("status_only", "Failure status only", ORANGE), ("first_failure", "First failing test shown", BLUE)]
SCOPES = [("humaneval_plus", "HumanEval+"), ("mbpp_plus", "MBPP+"), ("humaneval_plus+mbpp_plus", "Both")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------------------------------------------------------------- F1
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
w = 0.36
for ax, (src, title) in zip(axes, [(paper, "Paper (Kim 2026), recomputed from its package"),
                                   (ours, "Our reproduction (Kaggle, 2×T4, fp16)")]):
    for i, (scope, label) in enumerate(SCOPES):
        for j, (cond, _, col) in enumerate(COND):
            r = src[(scope, cond)]
            v = float(r["pct_repair_of_fail"]); lo, hi = map(float, r["repair_ci95"].split("-"))
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=col, edgecolor="white", linewidth=2, zorder=2)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=TEXT2, elinewidth=1.2, capsize=3, zorder=3)
            ax.text(x, hi + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, color=TEXT)
        n = src[(scope, "status_only")]["n_initial_fail"]
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{lab}\n(n = {src[(s, 'status_only')]['n_initial_fail']} failures)" for s, lab in SCOPES])
    ax.set_title(title, fontsize=11.5, color=TEXT, loc="left")
    style(ax)
axes[0].set_ylabel("Failing programs repaired (%)")
axes[0].set_ylim(0, 36)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in COND]
fig.legend(handles, [l for _, l, _ in COND], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.text(0.01, -0.03, "Qwen2.5-Coder-7B-Instruct, base revision prompt, greedy decoding. Error bars: 95% bootstrap CI over tasks. "
         "Our failures differ from the paper's (our runs generate their own first attempts).", fontsize=8.5, color=TEXT2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(figdir / "F1_repair_by_feedback.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- F2
fig, ax = plt.subplots(figsize=(10, 3.6))
rows = []
for src, who in [(paper, "Paper"), (ours, "Ours")]:
    for cond, clabel, _ in COND:
        r = src[("humaneval_plus+mbpp_plus", cond)]
        n = int(r["n_initial_fail"])
        ident = int(r["n_code_identical"]) + int(r.get("n_ast_identical", 0) or 0)
        change = int(r["n_code_change"])
        rows.append((f"{who}: {clabel.lower()}", 100 * ident / n, 100 * change / n, 100 * (n - ident - change) / n))
rows = rows[::-1]
for k, (lab, a, b, c) in enumerate(rows):
    left = 0
    for val, col in [(a, GRAY), (b, AQUA), (c, TEXT2)]:
        if val > 0:
            ax.barh(k, val, left=left, color=col, edgecolor="white", linewidth=2, height=0.62)
            if val >= 6:
                ax.text(left + val / 2, k, f"{val:.0f}%", ha="center", va="center", fontsize=9.5,
                        color=TEXT if col != TEXT2 else "white")
            left += val
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], color=TEXT)
ax.set_xlim(0, 100); ax.set_xlabel("Share of failing programs (HumanEval+ and MBPP+ combined)")
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
cats = [(GRAY, "Returned the same code (incl. comment/format-only)"), (AQUA, "Changed the code")]
if any(r[3] > 0 for r in rows):
    cats.append((TEXT2, "No usable code"))
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in cats], [l for _, l in cats],
          loc="upper center", ncol=len(cats), frameon=False, bbox_to_anchor=(0.45, 1.2), fontsize=9.5)
fig.tight_layout()
fig.savefig(figdir / "F2_source_relation.png", dpi=200, bbox_inches="tight")
print("wrote", sorted(p.name for p in figdir.iterdir()))
