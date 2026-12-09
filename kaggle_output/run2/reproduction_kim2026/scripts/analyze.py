"""Step 6: summarise our runs and compare them with the paper's numbers for the
same model and benchmarks (results/paper_reference_subset.csv).

Usage: python3 -I analyze.py <reproduction_kim2026 dir>
Writes results/summary.csv and results/comparison.md. Only benchmarks whose
runs are complete are reported; nothing is filled in for runs that do not exist.
"""
import csv, json, math, random, sys, collections
from pathlib import Path

root = Path(sys.argv[1])
runs, res = root / "runs", root / "results"
CONDS = {"status_only": "assigned_revise_failure_status_only",
         "first_failure": "assigned_revise_first_failure"}
BENCHES = ["humaneval_plus", "mbpp_plus"]


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def boot_ci(rows, n=2000, seed=0):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(bool(r["repaired"]))
    tasks, rng, vals = list(by), random.Random(seed), []
    if not tasks:
        return float("nan"), float("nan")
    for _ in range(n):
        s = [v for t in (rng.choice(tasks) for _ in tasks) for v in by[t]]
        vals.append(100 * sum(s) / len(s))
    vals.sort()
    return vals[int(.025 * n)], vals[int(.975 * n) - 1]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


summary, paired = [], []
scopes = [(b,) for b in BENCHES] + [tuple(BENCHES)]
for scope in scopes:
    name = "+".join(scope)
    init = [r for b in scope for r in jl(runs / "initial" / f"{b}.jsonl")]
    ev = [r for b in scope for r in jl(runs / "initial_eval" / f"{b}.jsonl")]
    if not init or not ev:
        continue
    n_mal = sum(r["malformed"] for r in init)
    st = collections.Counter(r["eval_status"] for r in ev)
    n_pass, n_fail = st["PASS"], st["FAIL"]
    n = n_pass + n_fail  # retained = determinate, well-formed candidates (paper §3.4.1)
    per_cond = {}
    for cname, cid in CONDS.items():
        rows = [r for b in scope for r in jl(runs / cid / f"{b}.jsonl")]
        if len(rows) != n_fail:
            print(f"skip {name} {cname}: {len(rows)} of {n_fail} revisions done")
            continue
        rows_det = [r for r in rows if r["repaired"] is not None]  # unresolved re-evaluations excluded
        rel = collections.Counter(r["source_relation"] for r in rows)
        rep = sum(bool(r["repaired"]) for r in rows_det)
        lo, hi = boot_ci(rows_det)
        per_cond[cname] = {r["task_id"]: r["repaired"] for r in rows}
        summary.append(dict(scope=name, condition=cname, n_generated=len(init), n_malformed=n_mal,
            n_unresolved=st["UNRESOLVED"], n_initial=n, n_initial_pass=n_pass, n_initial_fail=n_fail,
            n_code_identical=rel["exact_source_repeat"], n_ast_identical=rel["ast_identical"],
            n_code_change=rel["code_change"], n_preserve=rel["keep"],
            n_other=rel["no_code"] + rel["not_comparable"],
            n_repaired=rep, pct_repair_of_fail=round(100 * rep / n_fail, 2) if n_fail else None,
            repair_ci95=f"{lo:.1f}-{hi:.1f}",
            pass_rate_before=round(100 * n_pass / n, 2),
            pass_rate_after=round(100 * (n_pass + rep) / n, 2), gain_pp=round(100 * rep / n, 2)))
    if len(per_cond) == 2:
        s, f = per_cond["status_only"], per_cond["first_failure"]
        both = [t for t in s if s[t] is not None and f.get(t) is not None]
        b = sum(bool(f[t]) and not s[t] for t in both)
        c = sum(bool(s[t]) and not f[t] for t in both)
        paired.append(dict(scope=name, n_pairs=len(both), first_only=b, status_only=c,
                           mcnemar_p=round(mcnemar_exact(b, c), 4)))

if not summary:
    sys.exit("no complete runs yet")
with open(res / "summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

paper = {(r["scope"], r["condition"]): r for r in csv.DictReader(open(res / "paper_reference_subset.csv"))}
L = ["# Ours vs paper (Qwen2.5-Coder-7B-Instruct, base revision prompt)", "",
     "Paper column: computed from the authors' replication package for the same model and benchmark "
     "(`paper_reference_subset.csv`). Ours: our runs on Kaggle. Cells exist only for finished runs.", "",
     "| Benchmark | Condition | Metric | Paper | Ours | Δ (pp) | Ours inside paper CI? |",
     "|---|---|---|---|---|---|---|"]
for r in summary:
    p = paper.get((r["scope"], r["condition"]))
    if not p:
        continue
    lo, hi = map(float, p["repair_ci95"].split("-"))
    for metric, ours, theirs in [
        ("Initial pass rate %", r["pass_rate_before"], float(p["pass_rate_before"])),
        ("Initial failures (n)", r["n_initial_fail"], int(p["n_initial_fail"])),
        ("Code-identical revisions % of failures",
         round(100 * r["n_code_identical"] / r["n_initial_fail"], 2) if r["n_initial_fail"] else None,
         round(100 * int(p["n_code_identical"]) / int(p["n_initial_fail"]), 2)),
        ("Repair % of failures", r["pct_repair_of_fail"], float(p["pct_repair_of_fail"])),
        ("Pass-rate gain (pp)", r["gain_pp"], float(p["gain_pp"]))]:
        d = "" if ours is None or "(n)" in metric else f"{ours - theirs:+.2f}"
        inside = ("yes" if lo <= ours <= hi else "no") if metric.startswith("Repair") and ours is not None else ""
        L.append(f"| {r['scope']} | {r['condition']} | {metric} | {theirs} (CI {p['repair_ci95']})"
                 if metric.startswith("Repair") else f"| {r['scope']} | {r['condition']} | {metric} | {theirs}")
        L[-1] += f" | {ours} | {d} | {inside} |"
L += ["", "## Paired comparison: first failure vs status only (same failing candidates)", "",
      "| Scope | Pairs | Repaired only with first failure | Repaired only with status | Exact McNemar p |",
      "|---|---|---|---|---|"]
L += [f"| {p['scope']} | {p['n_pairs']} | {p['first_only']} | {p['status_only']} | {p['mcnemar_p']} |" for p in paired]
(res / "comparison.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
