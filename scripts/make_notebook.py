"""Builds kaggle/kim2026_reproduction.ipynb: a self-contained notebook that
writes the pipeline, prompts and paper reference numbers, starts vLLM, runs
HumanEval+ and MBPP+, analyses, and zips the outputs.
Usage (from reproduction_kim2026/): python3 scripts/make_notebook.py"""
import json
from pathlib import Path

S, W = Path("scripts"), "/kaggle/working/reproduction_kim2026"
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}
def wf(path, content): return code(f"%%writefile {path}\n" + content)

cells = [
md("# Reproduction of Kim (2026), RQ1 + RQ3, Qwen2.5-Coder-7B-Instruct\n\nRuns headless (Save & Run All) on GPU T4 x2 with internet on. Every stage appends to JSONL after each task. Outputs: `/kaggle/working/reproduction_kim2026/` and `reproduction_kim2026_outputs.zip`."),
code("!nvidia-smi\n!python --version\n!date -u"),
code(f"!mkdir -p {W}/scripts/prompts {W}/results {W}/logs\n%cd {W}"),
code("!pip install -q \"vllm\" \"evalplus==0.3.1\" openai 2>&1 | tail -5\n"
     "!python -c \"import vllm, torch, evalplus, sys; print('vllm', vllm.__version__, 'torch', torch.__version__, 'evalplus', evalplus.__version__, 'python', sys.version.split()[0])\""),
]
for f in ["kim_pipeline.py", "analyze.py"]:
    cells.append(wf(f"{W}/scripts/{f}", (S / f).read_text()))
for f in sorted((S / "prompts").iterdir()):
    cells.append(wf(f"{W}/scripts/prompts/{f.name}", f.read_text()))
cells.append(wf(f"{W}/results/paper_reference_subset.csv", Path("results/paper_reference_subset.csv").read_text()))
cells += [
md("## vLLM server: paper settings first (TP 2, 16k context), fp16 since T4 has no bf16. Falls back only if it won't start; the config used is logged."),
code("""import subprocess, time, urllib.request, os, json
os.chdir('/kaggle/working/reproduction_kim2026')
MODEL, REVISION = 'Qwen/Qwen2.5-Coder-7B-Instruct', 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
base = ['python', '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL, '--revision', REVISION,
        '--served-model-name', MODEL, '--dtype', 'half', '--gpu-memory-utilization', '0.85',
        '--seed', '0', '--port', '8000']
configs = [['--tensor-parallel-size', '2', '--max-model-len', '16384'],
           ['--tensor-parallel-size', '2', '--max-model-len', '16384', '--enforce-eager'],
           ['--tensor-parallel-size', '1', '--max-model-len', '8192', '--enforce-eager']]
server = None
for i, extra in enumerate(configs):
    log = open(f'logs/vllm_server_try{i}.log', 'w')
    server = subprocess.Popen(base + extra, stdout=log, stderr=subprocess.STDOUT)
    ok = False
    for t in range(90):
        try:
            urllib.request.urlopen('http://localhost:8000/v1/models', timeout=5); ok = True; break
        except Exception:
            if server.poll() is not None: break
            time.sleep(10)
    print('config', i, extra, 'ready' if ok else 'FAILED')
    if ok:
        open('logs/server_config.txt', 'w').write(' '.join(base + extra) + '\\n'); break
    server.kill(); time.sleep(5)
    print(open(f'logs/vllm_server_try{i}.log').read()[-3000:])
assert ok, 'vLLM did not start with any config'
print(open(f'logs/vllm_server_try{i}.log').read()[-2500:])"""),
code("""!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > env.txt
!python -c "import vllm, torch, evalplus, openai, sys; print('python', sys.version.split()[0]); print('vllm', vllm.__version__); print('torch', torch.__version__); print('evalplus', evalplus.__version__); print('openai', openai.__version__)" >> env.txt
!echo "model Qwen/Qwen2.5-Coder-7B-Instruct revision c03e6d358207e414f1eca0bb1891e29f1db0e242 dtype half" >> env.txt
!cat logs/server_config.txt >> env.txt
!cat env.txt"""),
md("## Smoke test: 3 HumanEval+ tasks in a separate folder (not reported)"),
code("!python scripts/kim_pipeline.py all --bench humaneval_plus --out smoke --limit 3 --workers 3 2>&1 | grep -E '^\\[|Error|Traceback' | tail -20"),
md("## Main runs"),
]
for b in ["humaneval_plus", "mbpp_plus"]:
    cells.append(code(f"""t0 = time.time()
!python scripts/kim_pipeline.py all --bench {b} --out . --workers 32 > logs/{b}.log 2>&1
!grep -c '^\\[' logs/{b}.log; grep -E 'Error|Traceback' logs/{b}.log | tail -5; tail -3 logs/{b}.log
open('logs/wall_clock.txt', 'a').write(f'{b} {{round(time.time()-t0)}} s\\n'); print(open('logs/wall_clock.txt').read())"""))
cells += [
md("## Analysis"),
code("!python scripts/analyze.py . && cat results/summary.csv"),
code("""server.terminate()
%cd /kaggle/working
!zip -qr reproduction_kim2026_outputs.zip reproduction_kim2026 -x 'reproduction_kim2026/smoke/*'
!ls -la reproduction_kim2026_outputs.zip"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path("kaggle/kim2026_reproduction.ipynb").write_text(json.dumps(nb, indent=1))
print(len(cells), "cells")
