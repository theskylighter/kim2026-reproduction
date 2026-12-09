"""Reproduction of Kim (2026), RQ1 + RQ3 (base revision prompt), on
HumanEval+ and MBPP+ with EvalPlus 0.3.1.

The replication package has the exact prompts but no inference code and no
model responses, so this file rebuilds the pipeline from the paper (§3.4,
Listings 1, 3, 7) and the package's configs. Every point where we had to
guess is marked ASSUMPTION and listed in results/deviations.md.

Stages (each one resumes: tasks already in its JSONL are skipped):
  generate  initial candidate per task (Listing 1)          -> runs/initial/<bench>.jsonl
  evaluate  full-suite EvalPlus run + first-failure record   -> runs/initial_eval/<bench>.jsonl
  revise    two revision conditions for every initial FAIL   -> runs/<condition>/<bench>.jsonl
            and fresh evaluation of every changed revision

Usage:
  python kim_pipeline.py all --bench humaneval_plus --base-url http://localhost:8000/v1 \
      --model Qwen/Qwen2.5-Coder-7B-Instruct --out . [--limit 5] [--workers 16]
"""
from __future__ import annotations

import argparse, ast, json, os, pickle, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"

# Paper Table 2 / package configs/benchmarks.toml + configs/result_unstable_tasks.json
EXCLUDED = {"humaneval_plus": {"HumanEval/32"}, "mbpp_plus": {"Mbpp/599"}}
DATASET_VERSION = {"humaneval_plus": "v0.1.10", "mbpp_plus": "v0.2.0"}

# Package configs/inference.toml [decoding]
DECODING = dict(temperature=0.0, top_p=1.0, seed=0, max_tokens=4096, n=1,
                presence_penalty=0.0, frequency_penalty=0.0)

# Package configs/evaluation.toml [evalplus]
MIN_TIME_LIMIT = 1.0
GT_TIME_LIMIT_FACTOR = 4.0
CONFIRM_MULTIPLIER = 1.5  # [timeouts] confirmation_multiplier

CONDITIONS = {
    # condition id (package configs/conditions.toml) -> template file
    "assigned_revise_failure_status_only": "assigned_revise_failure_status_only.txt",
    "assigned_revise_first_failure": "rq2a_fail_revise.txt",  # = paper Listing 3
}


# ----------------------------------------------------------------- utilities
def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def append_jsonl(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def fill(template: str, **kw) -> str:
    for k, v in kw.items():
        template = template.replace("{{" + k + "}}", v)
    assert "{{" not in template, template
    return template


def norm(src: str) -> str:
    # configs/evaluation.toml: line_ending_normalization = crlf_and_cr_to_lf_only, trim_source = false
    return src.replace("\r\n", "\n").replace("\r", "\n")


FENCE = re.compile(r"^```[^\n`]*$", re.M)


def extract_code(response: str) -> tuple[str | None, str]:
    """Paper §3.4.1: exactly one complete, non-empty fenced block whose opening
    fence is labelled python or unlabelled; anything else is malformed."""
    fences = list(FENCE.finditer(response))
    if len(fences) != 2:
        return None, f"malformed:{len(fences)}_fence_lines"
    opening = fences[0].group(0)[3:].strip().lower()
    if opening not in ("", "python", "py"):  # ASSUMPTION: 'py' accepted as python
        return None, f"malformed:label_{opening}"
    if fences[1].group(0).strip() != "```":
        return None, "malformed:bad_closing_fence"
    body = response[fences[0].end() + 1: fences[1].start()]
    if not body.strip():
        return None, "malformed:empty"
    return body, "ok"


def code_relation(initial: str, revised: str) -> str:
    a, b = norm(initial), norm(revised)
    if a == b:
        return "exact_source_repeat"
    try:
        same = ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return "not_comparable"  # revised code does not parse -> non-executable
    return "ast_identical" if same else "code_change"


# ----------------------------------------------------------------- model call
class Model:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY"):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=1800)
        self.model = model

    def __call__(self, prompt: str) -> dict:
        t0 = time.time()
        # One user message, no system message: the server applies the model's
        # chat template (paper: prompt_input_mode = chat-template-token-ids).
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], **DECODING)
        return dict(raw_response=r.choices[0].message.content or "",
                    finish_reason=r.choices[0].finish_reason,
                    prompt_tokens=r.usage.prompt_tokens if r.usage else None,
                    completion_tokens=r.usage.completion_tokens if r.usage else None,
                    latency_s=round(time.time() - t0, 3))


# ----------------------------------------------------------------- benchmark
def load_bench(bench: str):
    from evalplus.data import (get_human_eval_plus, get_human_eval_plus_hash,
                               get_mbpp_plus, get_mbpp_plus_hash)
    from evalplus.evaluate import get_groundtruth
    v = DATASET_VERSION[bench]
    if bench == "humaneval_plus":
        problems, h, nn = get_human_eval_plus(version=v), get_human_eval_plus_hash(version=v), []
    else:
        from evalplus.evaluate import MBPP_OUTPUT_NOT_NONE_TASKS
        problems, h, nn = get_mbpp_plus(version=v), get_mbpp_plus_hash(version=v), MBPP_OUTPUT_NOT_NONE_TASKS
    expected = get_groundtruth(problems, h, nn)
    problems = {k: p for k, p in problems.items() if k not in EXCLUDED[bench]}
    return problems, expected


def task_specification(problem: dict) -> str:
    # ASSUMPTION: the task specification is the dataset's `prompt` field
    # (HumanEval+: signature + docstring; MBPP+: docstring with one example assert).
    return problem["prompt"].strip("\n")


# ----------------------------------------------------------------- evaluation
PROBE = r'''
import json, pickle, sys, traceback
src, entry, inp = pickle.load(open(sys.argv[1], "rb"))
g = {"__name__": "__candidate__"}
try:
    exec(compile(src, "<string>", "exec"), g)
    out = g[entry](*inp)
    try:
        print(json.dumps({"ok": True, "actual": json.dumps(out, separators=(",", ":"))}))
    except Exception:
        print(json.dumps({"ok": True, "actual": None}))
except BaseException as e:
    print(json.dumps({"ok": False, "exc": f"{type(e).__name__}: {e}" if str(e) else type(e).__name__,
                      "msg": str(e), "tb": traceback.format_exc()}))
'''


def _probe(src: str, entry: str, inp, timeout: float) -> dict:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "case.pkl"
        f.write_bytes(pickle.dumps([src, entry, inp]))
        try:
            p = subprocess.run([sys.executable, "-I", "-c", PROBE, str(f)], cwd=d,
                               capture_output=True, text=True, timeout=timeout)
            return json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            return {"ok": None}


def _dump(x):
    try:
        return json.dumps(x, separators=(",", ":"))
    except TypeError:
        return None


MAX_FIELD_CHARS = 1000   # longest record in the paper's package is 1,063 chars in total
MAX_FEEDBACK_CHARS = 6000


def cap_feedback(fb: str) -> str:
    """ASSUMPTION: cap each line at 1,000 characters (and the record at 6,000).
    Some EvalPlus stress inputs are millions of characters long and would not
    fit the 16,384-token context. No record in the package exceeds 1,063
    characters, so every case the paper shows is unchanged by this cap."""
    out = []
    for line in fb.split("\n"):
        if len(line) > MAX_FIELD_CHARS:
            line = line[:MAX_FIELD_CHARS] + f" ... [truncated; {len(line)} characters in total]"
        out.append(line)
    s = "\n".join(out)
    if len(s) > MAX_FEEDBACK_CHARS:
        s = s[:MAX_FEEDBACK_CHARS] + "\n... [failure record truncated]\n"
    return s


def first_failure_feedback(problem, expected, src, suite, idx) -> str:
    """Render the first failing input in the format of the package's
    first_failure_feedback field (Suite / Input index / Result / Message /
    Input / Expected / Actual / Exception / Candidate traceback).
    ASSUMPTION: the traceback comes from our probe, not the authors' worker,
    so its file paths and line numbers differ."""
    inp = problem[f"{suite}_input"][idx]
    exp = expected[suite][idx]
    r = _probe(src, problem["entry_point"], inp, timeout=20)
    lines = [f"Suite: {suite}", f"Input index: {idx}"]
    if r.get("ok") is False:
        lines += ["Result: error"]
        if r.get("msg"):
            lines += [f"Message: {r['msg']}"]
    else:
        lines += ["Result: failure"]
    if _dump(inp) is not None:
        lines += [f"Input: {_dump(inp)}"]
    if _dump(exp) is not None:
        lines += [f"Expected: {_dump(exp)}"]
    if r.get("ok") is True and r.get("actual") is not None:
        lines += [f"Actual: {r['actual']}"]
    if r.get("ok") is False:
        lines += [f"Exception: {r['exc']}", "Candidate traceback:", r["tb"].rstrip("\n")]
    else:
        lines += ["Exception: AssertionError", "Candidate traceback:",
                  "Traceback (most recent call last):\n  (output comparison)\nAssertionError"]
    return cap_feedback("\n".join(lines) + "\n")


def prompt_imports(problem: dict) -> str:
    return "\n".join(l for l in problem["prompt"].splitlines()
                     if re.match(r"\s*(import|from)\s+\S+", l) and not l.startswith((" ", "\t")))


def evaluate(bench, problem, expected_all, src) -> dict:
    """Complete suite (base then plus, fast_check off). Timeout -> one rerun
    with a 1.5x longer limit; still timing out -> unresolved.
    ASSUMPTION: the task prompt's top-level import lines (e.g. `from typing
    import List`) are prepended at execution time. The package's first-failure
    records contain 0 missing-import NameErrors over 542 HumanEval+/MBPP+
    failures, so the authors' adapter evidently supplied them. The stored
    candidate source (used for code-relation labels) is unchanged."""
    from evalplus.evaluate import check_correctness
    imp = prompt_imports(problem)
    src = (imp + "\n" + src) if imp else src
    exp = expected_all[problem["task_id"]]
    dataset = "humaneval" if bench == "humaneval_plus" else "mbpp"
    res = None
    for attempt, factor in enumerate([GT_TIME_LIMIT_FACTOR, GT_TIME_LIMIT_FACTOR * CONFIRM_MULTIPLIER]):
        r = check_correctness(dataset, 0, problem, src, exp, base_only=False, fast_check=False,
                              identifier=problem["task_id"],
                              min_time_limit=MIN_TIME_LIMIT * (1 if attempt == 0 else CONFIRM_MULTIPLIER),
                              gt_time_limit_factor=factor)
        stats = [r["base"][0], r["plus"][0]]
        res = r
        if "timeout" not in stats:
            break
    base_stat, base_det = res["base"]
    plus_stat, plus_det = res["plus"]
    stats = [base_stat, plus_stat]
    if stats == ["pass", "pass"]:
        return dict(eval_status="PASS", base=base_stat, plus=plus_stat, timeout_rerun=attempt == 1)
    if "timeout" in stats and "fail" not in stats:
        return dict(eval_status="UNRESOLVED", base=base_stat, plus=plus_stat, timeout_rerun=True)
    # first failure: first False in base, else in plus (evaluator order, unsorted)
    for suite, stat, det in (("base", base_stat, base_det), ("plus", plus_stat, plus_det)):
        if stat == "pass":
            continue
        det = list(det or [])
        idx = det.index(False) if False in det else len(det)  # crash/timeout stops at len(det)
        idx = min(idx, len(problem[f"{suite}_input"]) - 1)
        return dict(eval_status="FAIL", base=base_stat, plus=plus_stat, timeout_rerun=attempt == 1,
                    first_failure={"suite": suite, "input_index": idx},
                    first_failure_feedback=first_failure_feedback(problem, exp, src, suite, idx))
    return dict(eval_status="UNRESOLVED", base=base_stat, plus=plus_stat)


# ----------------------------------------------------------------- stages
def stage_generate(a, model, problems):
    out = Path(a.out) / "runs/initial" / f"{a.bench}.jsonl"
    done = {r["task_id"] for r in read_jsonl(out)}
    tmpl = (PROMPTS / "initial_generation.txt").read_text()
    todo = [t for t in problems if t not in done][: a.limit or None]

    def one(tid):
        prompt = fill(tmpl, task_specification=task_specification(problems[tid]))
        r = model(prompt)
        src, why = extract_code(r["raw_response"])
        return dict(task_id=tid, benchmark=a.bench, stage="initial", model=a.model, **r,
                    source=src, extraction=why, malformed=src is None)

    with ThreadPoolExecutor(a.workers) as ex:
        for i, row in enumerate(ex.map(one, todo), 1):
            append_jsonl(out, row)
            print(f"[generate {a.bench}] {i}/{len(todo)} {row['task_id']} {row['extraction']}", flush=True)


def stage_evaluate(a, problems, expected):
    src_rows = {r["task_id"]: r for r in read_jsonl(Path(a.out) / "runs/initial" / f"{a.bench}.jsonl")}
    out = Path(a.out) / "runs/initial_eval" / f"{a.bench}.jsonl"
    done = {r["task_id"] for r in read_jsonl(out)}
    todo = [t for t in src_rows if t not in done and not src_rows[t]["malformed"]]
    for i, tid in enumerate(todo, 1):
        ev = evaluate(a.bench, problems[tid], expected, src_rows[tid]["source"])
        append_jsonl(out, dict(task_id=tid, benchmark=a.bench, **ev))
        print(f"[evaluate {a.bench}] {i}/{len(todo)} {tid} {ev['eval_status']}", flush=True)


def stage_revise(a, model, problems, expected):
    init = {r["task_id"]: r for r in read_jsonl(Path(a.out) / "runs/initial" / f"{a.bench}.jsonl")}
    ev = {r["task_id"]: r for r in read_jsonl(Path(a.out) / "runs/initial_eval" / f"{a.bench}.jsonl")}
    fails = [t for t, r in ev.items() if r["eval_status"] == "FAIL"]
    for cond, tfile in CONDITIONS.items():
        out = Path(a.out) / "runs" / cond / f"{a.bench}.jsonl"
        done = {r["task_id"] for r in read_jsonl(out)}
        tmpl = (PROMPTS / tfile).read_text()
        todo = [t for t in fails if t not in done]

        def one(tid):
            kw = dict(task_specification=task_specification(problems[tid]),
                      initial_source=init[tid]["source"])
            if "first_failure_feedback" in tmpl:
                kw["first_failure_feedback"] = cap_feedback(ev[tid]["first_failure_feedback"])
            r = model(fill(tmpl, **kw))
            return tid, r

        with ThreadPoolExecutor(a.workers) as ex:
            for i, (tid, r) in enumerate(ex.map(one, todo), 1):
                resp = r["raw_response"]
                row = dict(task_id=tid, benchmark=a.bench, condition=cond, model=a.model, **r)
                if resp.strip() == "PRESERVE":
                    row.update(response_kind="preserve", source_relation="keep", repaired=False,
                               eval_source="INITIAL_RESULT_REUSED_KEEP")
                else:
                    src, why = extract_code(resp)
                    if src is None:
                        row.update(response_kind="malformed", extraction=why, source_relation="no_code",
                                   repaired=False, eval_source="NOT_EVALUATED_MALFORMED")
                    else:
                        rel = code_relation(init[tid]["source"], src)
                        row.update(response_kind="code", source=src, source_relation=rel)
                        if rel == "exact_source_repeat":
                            row.update(repaired=False, eval_source="INITIAL_RESULT_REUSED_EXACT_REPEAT")
                        elif rel == "not_comparable":
                            row.update(repaired=False, eval_source="NOT_EVALUATED_NON_EXECUTABLE")
                        else:  # AST-identical and code changes are evaluated fresh
                            e = evaluate(a.bench, problems[tid], expected, src)
                            row.update(eval_status=e["eval_status"], eval_source="FRESH_POST_REPAIR_EXECUTION",
                                       repaired=(e["eval_status"] == "PASS") if e["eval_status"] != "UNRESOLVED" else None)
                append_jsonl(out, row)
                print(f"[revise {cond} {a.bench}] {i}/{len(todo)} {tid} {row['source_relation']} repaired={row['repaired']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "evaluate", "revise", "all"])
    ap.add_argument("--bench", required=True, choices=list(DATASET_VERSION))
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--out", default=".")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (dry runs)")
    ap.add_argument("--workers", type=int, default=16, help="concurrent model requests")
    a = ap.parse_args()

    problems, expected = load_bench(a.bench)
    if a.limit:
        problems = dict(list(problems.items())[: a.limit])
    model = Model(a.base_url, a.model) if a.stage in ("generate", "revise", "all") else None
    if a.stage in ("generate", "all"):
        stage_generate(a, model, problems)
    if a.stage in ("evaluate", "all"):
        stage_evaluate(a, problems, expected)
    if a.stage in ("revise", "all"):
        stage_revise(a, model, problems, expected)


if __name__ == "__main__":
    main()
