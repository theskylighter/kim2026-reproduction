"""Builds colab/kim2026_reproduction_colab.ipynb: the Colab (free tier, one T4)
version of the Kaggle notebook. Differences, all recorded in env.txt:
- one T4 (15 GB) cannot hold the 7B model in fp16 (~15.2 GB), so the server
  uses Qwen's official GPTQ-Int8 release of the same model, with the official
  AWQ (4-bit) release as fallback;
- context 8,192 instead of 16,384 (memory);
- outputs are kept on Google Drive so a Colab disconnect loses nothing; rerun
  the cells and every stage resumes.
Usage (from reproduction_kim2026/): python3 scripts/make_colab.py"""
import json
from pathlib import Path

S = Path("scripts")
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}

def wf(rel, content):
    # write via Python so the target folder (on Drive) can be chosen at run time
    return code(f"open(f'{{W}}/{rel}', 'w').write({content!r}); print('wrote {rel}')")

cells = [
md("# Kim (2026) reproduction: Colab version (one T4)\n\n"
   "1. **Runtime → Change runtime type → T4 GPU**, then Save.\n"
   "2. Run the cells **one at a time from the top** (Shift+Enter). Approve the Google Drive prompt: results are saved there, so a disconnect loses nothing.\n"
   "3. If Colab disconnects, reconnect and run the cells from the top again; finished tasks are skipped.\n\n"
   "**Not identical to the paper's setup:** one T4 cannot hold the 7B model in fp16, so this uses Qwen's official **8-bit (GPTQ-Int8)** release of the same model. Report it as a quantised run."),
code("!nvidia-smi\n!python --version\n!date -u"),
code("""USE_DRIVE = True
import os
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    W = '/content/drive/MyDrive/reproduction_kim2026_colab'
else:
    W = '/content/reproduction_kim2026_colab'
for d in ['scripts/prompts', 'results', 'logs']:
    os.makedirs(f'{W}/{d}', exist_ok=True)
os.chdir(W); print(W)"""),
code("!pip install -q \"vllm\" \"evalplus==0.3.1\" openai 2>&1 | tail -5\n"
     "!python -c \"import vllm, torch, evalplus, sys; print('vllm', vllm.__version__, 'torch', torch.__version__, 'evalplus', evalplus.__version__, 'python', sys.version.split()[0])\""),
md("If the install asks you to **restart the session**, do it, then run the Drive cell above again and continue from the next cell."),
]
for f in ["kim_pipeline.py", "analyze.py"]:
    cells.append(wf(f"scripts/{f}", (S / f).read_text()))
for f in sorted((S / "prompts").iterdir()):
    cells.append(wf(f"scripts/prompts/{f.name}", f.read_text()))
cells.append(wf("results/paper_reference_subset.csv", Path("results/paper_reference_subset.csv").read_text()))
cells += [
md("## vLLM server: GPTQ-Int8 first, AWQ as fallback (one T4)"),
code("""import subprocess, time, urllib.request
os.chdir(W)
CANDIDATES = [  # (served model id, extra args)
    ('Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int8', ['--quantization', 'gptq']),
    ('Qwen/Qwen2.5-Coder-7B-Instruct-AWQ', ['--quantization', 'awq']),
]
server, SERVED = None, None
for i, (mid, extra) in enumerate(CANDIDATES):
    cmd = ['python', '-m', 'vllm.entrypoints.openai.api_server', '--model', mid, '--served-model-name', mid,
           '--dtype', 'half', '--max-model-len', '8192', '--gpu-memory-utilization', '0.90',
           '--seed', '0', '--port', '8000'] + extra
    log = open(f'logs/vllm_server_try{i}.log', 'w')
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    ok = False
    for t in range(90):
        try:
            urllib.request.urlopen('http://localhost:8000/v1/models', timeout=5); ok = True; break
        except Exception:
            if server.poll() is not None: break
            time.sleep(10)
    print(mid, 'ready' if ok else 'FAILED')
    if ok:
        SERVED = mid; open('logs/server_config.txt', 'w').write(' '.join(cmd) + '\\n'); break
    server.kill(); time.sleep(5)
    print(open(f'logs/vllm_server_try{i}.log').read()[-3000:])
assert SERVED, 'vLLM did not start: paste the log above to Claude'
print(open(f'logs/vllm_server_try{i}.log').read()[-2000:])"""),
code("""!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > env.txt
!python -c "import vllm, torch, evalplus, openai, sys; print('python', sys.version.split()[0]); print('vllm', vllm.__version__); print('torch', torch.__version__); print('evalplus', evalplus.__version__); print('openai', openai.__version__)" >> env.txt
!echo "platform colab-free-T4 served_model $SERVED" >> env.txt
!cat logs/server_config.txt >> env.txt
!cat env.txt"""),
md("## Smoke test: 3 HumanEval+ tasks in a separate folder (not reported)"),
code("!python scripts/kim_pipeline.py all --bench humaneval_plus --model $SERVED --out smoke --limit 3 --workers 3 2>&1 | grep -E '^\\[|Error|Traceback' | tail -20"),
md("## Main runs"),
]
for b in ["humaneval_plus", "mbpp_plus"]:
    cells.append(code(f"""t0 = time.time()
!python scripts/kim_pipeline.py all --bench {b} --model $SERVED --out . --workers 16 > logs/{b}.log 2>&1
!grep -c '^\\[' logs/{b}.log; grep -E 'Error|Traceback' logs/{b}.log | tail -5; tail -3 logs/{b}.log
open('logs/wall_clock.txt', 'a').write(f'{b} {{round(time.time()-t0)}} s\\n'); print(open('logs/wall_clock.txt').read())"""))
cells += [
md("## Analysis and download"),
code("!python scripts/analyze.py . && cat results/summary.csv"),
code("""server.terminate()
!cd .. && zip -qr /content/reproduction_kim2026_colab_outputs.zip $(basename $W) -x '*/smoke/*'
from google.colab import files
files.download('/content/reproduction_kim2026_colab_outputs.zip')"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path("colab").mkdir(exist_ok=True)
Path("colab/kim2026_reproduction_colab.ipynb").write_text(json.dumps(nb, indent=1))
print(len(cells), "cells")
