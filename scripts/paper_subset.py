"""Step 2: the paper's own numbers for our subset, computed from the
replication package (no GPU). Model = Qwen2.5-Coder-7B-Instruct.

Usage: python3 -I paper_subset.py <replication_package_dir> <out_csv>
"""
import csv, random, sys, collections
from pathlib import Path

pkg, out = Path(sys.argv[1]), Path(sys.argv[2])
can = pkg / "data/refined/canonical"
MODEL = "qwen2.5-coder-7b-instruct"
BENCHES = ["humaneval_plus", "mbpp_plus", "bigcodebench_instruct"]
CONDS = {"status_only": "assigned_revise_failure_status_only",
         "first_failure": "assigned_revise_first_failure"}

init = [r for r in csv.DictReader(open(can / "rq1_candidate_outcomes.csv")) if r["model_id"] == MODEL]
rq3 = [r for r in csv.DictReader(open(can / "rq3_candidate_condition_outcomes.csv")) if r["model_id"] == MODEL]

def boot_ci(rows, key, n=2000, seed=0):
    """95% CI of mean(key) resampling task ids (cluster bootstrap)."""
    by_task = collections.defaultdict(list)
    for r in rows: by_task[r["task_id"]].append(key(r))
    tasks = list(by_task); rng = random.Random(seed); vals = []
    for _ in range(n):
        s = [v for t in (rng.choice(tasks) for _ in tasks) for v in by_task[t]]
        vals.append(100 * sum(s) / len(s))
    vals.sort(); return vals[int(.025 * n)], vals[int(.975 * n) - 1]

rows = []
scopes = [("humaneval_plus",), ("mbpp_plus",), ("humaneval_plus", "mbpp_plus"), tuple(BENCHES)]
for scope in scopes:
    name = "+".join(scope)
    ini = [r for r in init if r["benchmark_id"] in scope]
    n, n_fail = len(ini), sum(r["actual_status"] == "FAIL" for r in ini)
    n_pass = n - n_fail
    for cname, cid in CONDS.items():
        rr = [r for r in rq3 if r["benchmark_id"] in scope and r["condition_id"] == cid]
        assert len(rr) == n_fail, (name, cname, len(rr), n_fail)
        cnt = collections.Counter(r["code_relation"] for r in rr)
        rep = sum(r["repair"] == "true" for r in rr)
        lo, hi = boot_ci(rr, lambda r: r["repair"] == "true")
        rows.append(dict(scope=name, condition=cname, n_initial=n, n_initial_pass=n_pass,
            n_initial_fail=n_fail, n_code_identical=cnt["exact_source_repeat"],
            n_ast_identical=cnt.get("ast_identical", 0) + cnt.get("ast_preserving_source_change", 0),
            n_code_change=cnt["code_change"], n_other=n_fail - cnt["exact_source_repeat"] - cnt["code_change"]
                - cnt.get("ast_identical", 0) - cnt.get("ast_preserving_source_change", 0),
            n_repaired=rep, pct_repair_of_fail=round(100 * rep / n_fail, 2),
            repair_ci95=f"{lo:.1f}-{hi:.1f}",
            pass_rate_before=round(100 * n_pass / n, 2), pass_rate_after=round(100 * (n_pass + rep) / n, 2),
            gain_pp=round(100 * rep / n, 2)))
    # paired: same candidates under both conditions
    s = {r["candidate_id"]: r["repair"] == "true" for r in rq3 if r["benchmark_id"] in scope and r["condition_id"] == CONDS["status_only"]}
    f = {r["candidate_id"]: r["repair"] == "true" for r in rq3 if r["benchmark_id"] in scope and r["condition_id"] == CONDS["first_failure"]}
    b = sum(f[c] and not s[c] for c in s); c_ = sum(s[c] and not f[c] for c in s)
    print(f"{name}: discordant pairs first-only={b} status-only={c_}")

with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
