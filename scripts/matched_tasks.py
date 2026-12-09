"""Sensitivity check: restrict our results to the tasks the paper retained for
Qwen2.5-Coder-7B (the paper dropped malformed / unresolved first attempts, so
its HumanEval+/MBPP+ task sets for this model are 161 / 345, ours 163 / 375).
Also reports per-task agreement of the initial PASS/FAIL status.

Usage: python3 -I matched_tasks.py <package_dir> <our reproduction_kim2026 output dir>
Writes <out>/results/matched_tasks.md
"""
import csv, json, math, sys, collections
from pathlib import Path

pkg, out = Path(sys.argv[1]), Path(sys.argv[2])
MODEL = "qwen2.5-coder-7b-instruct"
paper = {(r["benchmark_id"], r["task_id"]): r["actual_status"]
         for r in csv.DictReader(open(pkg / "data/refined/canonical/rq1_candidate_outcomes.csv"))
         if r["model_id"] == MODEL}
CONDS = {"status_only": "assigned_revise_failure_status_only", "first_failure": "assigned_revise_first_failure"}
BENCH = ["humaneval_plus", "mbpp_plus"]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


L = ["# Like-for-like check: only tasks the paper also retained for this model", "",
     "## Initial status agreement, task by task", "",
     "| Benchmark | Tasks in both | Same status | Paper PASS, ours FAIL | Paper FAIL, ours PASS | Ours only (paper excluded) |",
     "|---|---|---|---|---|---|"]
rows = {}
for b in BENCH:
    ev = {r["task_id"]: r["eval_status"] for r in jl(out / "runs/initial_eval" / f"{b}.jsonl")}
    both = [t for t in ev if (b, t) in paper and ev[t] in ("PASS", "FAIL")]
    same = sum(ev[t] == paper[(b, t)] for t in both)
    pf = sum(paper[(b, t)] == "PASS" and ev[t] == "FAIL" for t in both)
    fp = sum(paper[(b, t)] == "FAIL" and ev[t] == "PASS" for t in both)
    L.append(f"| {b} | {len(both)} | {same} ({100*same/len(both):.1f}%) | {pf} | {fp} | {sum((b, t) not in paper for t in ev)} |")
    rows[b] = (ev, set(both))

L += ["", "## Repair on matched tasks (our runs, failures among tasks the paper retained)", "",
      "| Scope | Condition | Initial pass % (ours / paper) | Failures | Repaired | Repair % of failures |",
      "|---|---|---|---|---|---|"]
pairs = {}
for scope in [(b,) for b in BENCH] + [tuple(BENCH)]:
    name = "+".join(scope)
    n = sum(len(rows[b][1]) for b in scope)
    our_pass = sum(rows[b][0][t] == "PASS" for b in scope for t in rows[b][1])
    pap_pass = sum(paper[(b, t)] == "PASS" for b in scope for t in rows[b][1])
    for cname, cid in CONDS.items():
        rr = [r for b in scope for r in jl(out / "runs" / cid / f"{b}.jsonl") if r["task_id"] in rows[b][1]]
        rep = sum(bool(r["repaired"]) for r in rr)
        pairs[(name, cname)] = {(r["benchmark"], r["task_id"]): bool(r["repaired"]) for r in rr}
        L.append(f"| {name} | {cname} | {100*our_pass/n:.2f} / {100*pap_pass/n:.2f} | {len(rr)} | {rep} | {100*rep/len(rr):.2f} |")
L += ["", "| Scope | Repaired only with first failure | Only with status | Exact McNemar p |", "|---|---|---|---|"]
for scope in [(b,) for b in BENCH] + [tuple(BENCH)]:
    name = "+".join(scope)
    s, f = pairs[(name, "status_only")], pairs[(name, "first_failure")]
    b_ = sum(f[k] and not s[k] for k in s); c_ = sum(s[k] and not f[k] for k in s)
    L.append(f"| {name} | {b_} | {c_} | {mcnemar(b_, c_):.4f} |")
(out / "results/matched_tasks.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
