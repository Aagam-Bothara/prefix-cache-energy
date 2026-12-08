"""
Do the cached-token result and the hold carry over to a larger model? One Modal A100 80 GB,
SGLang with the same pinned flags as run_all.sh, and a reduced version of the two sweeps:

  discount   Miss and Hit at L = 0, 2048, 8192 with 1 and 128 output tokens, c = 1, 3 windows each
  hold       pauses of 0 to 5 s after RAG-shaped requests (L 5440, out 21), traced, 3 windows each

  LM_MODEL=Qwen/Qwen2.5-14B-Instruct modal run large_model_modal.py
  LM_MODEL=Qwen/Qwen2.5-32B-Instruct modal run large_model_modal.py
"""
import os

import modal

MODEL = os.environ.get("LM_MODEL", "Qwen/Qwen2.5-14B-Instruct")
GPU = os.environ.get("LM_GPU", "A100-80GB")
HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("large-model-check")
image = (modal.Image.from_registry("lmsysorg/sglang:v0.5.21", add_python="3.11")
         .entrypoint([])
         .add_local_file(os.path.join(HERE, "harness.py"), "/root/exp/harness.py"))
cache = modal.Volume.from_name("prefix-cache-hf", create_if_missing=True)
# Gated models (e.g. meta-llama/*) need a Hugging Face token. Create a Modal secret that holds
# HF_TOKEN and pass its name in LM_HF_SECRET when deploying; ungated models need nothing.
HF_SECRET = os.environ.get("LM_HF_SECRET", "")
SECRETS = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []


def _sync(patterns, dest):
    """Copy result files to the volume and commit, so a dropped client loses nothing."""
    import glob
    import shutil
    os.makedirs(dest, exist_ok=True)
    for pat in patterns:
        for path in glob.glob(pat):
            shutil.copy(path, dest)
    try:
        cache.commit()
    except Exception as e:                      # e.g. a download still writing; try again next round
        print("volume commit skipped:", e, flush=True)


def _run_synced(cmd, cwd, env, patterns, dest):
    import subprocess
    import threading
    stop = threading.Event()

    def loop():
        while not stop.wait(120):
            _sync(patterns, dest)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    rc = subprocess.run(cmd, cwd=cwd, env=env).returncode
    stop.set()
    t.join(5)
    with open(os.path.join(cwd, "DONE"), "w") as f:
        f.write(str(rc))
    _sync(patterns + [os.path.join(cwd, "DONE")], dest)
    return rc

SCRIPT = r"""
set -euo pipefail
PORT=30000
python -m sglang.launch_server --model-path "$MODEL" --dtype bfloat16 --port $PORT --schedule-policy fcfs \
    --page-size 1 --chunked-prefill-size 8192 > server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
until curl -sf "localhost:$PORT/health_generate" > /dev/null; do
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died while loading"; tail -30 server.log; exit 1; }
    sleep 5
done
sleep 30
nvidia-smi --query-gpu=name,driver_version,power.limit,memory.used,clocks.sm --format=csv,noheader
python harness.py check --url "http://localhost:$PORT" --modes miss,hit --L 8192
OUT=$(python harness.py idle); echo "$OUT"; W=$(awk '/^idle:/ {print $2}' <<< "$OUT")
echo "== discount == $(date +%H:%M:%S)"
python harness.py sweep --url "http://localhost:$PORT" --csv results_large.csv --modes miss,hit --L 0,2048,8192 \
    --out 1,128 --conc 1 --repeats 3 --min-requests 20 --tag large-discount --idle-watts "$W"
echo "== hold == $(date +%H:%M:%S)"
python harness.py sweep --url "http://localhost:$PORT" --csv results_large_hold.csv --modes hit --L 5440 --out 21 \
    --think 0,0.25,0.5,1,2,5 --repeats 3 --min-requests 10 --tag decay-rag --idle-watts "$W" --trace 0.02
echo "ALL_DONE $(date +%H:%M:%S)"
"""


@app.function(image=image, gpu=GPU, cpu=8.0, memory=49152, timeout=4 * 3600, volumes={"/cache": cache},
              secrets=SECRETS)
def run(model: str, name: str):
    import glob
    import subprocess
    env = dict(os.environ, HF_HOME="/cache/hf", PATH="/opt/sglang/bin:" + os.environ["PATH"], MODEL=model)
    rc = _run_synced(["bash", "-c", SCRIPT], "/root/exp", env, ["/root/exp/results_large*", "/root/exp/server.log"], f"/cache/out/{name}")
    out = {"returncode": rc, "files": {}}
    for path in glob.glob("/root/exp/results_large*") + ["/root/exp/server.log"]:
        if os.path.exists(path):
            with open(path, errors="replace") as f:
                text = f.read()
            out["files"][os.path.basename(path)] = text if not path.endswith(".log") else text[-8000:]
    return out


@app.local_entrypoint()
def main(tag: str = ""):
    short = MODEL.split("/")[-1].lower().replace("-instruct", "")
    name = f"large_2026-12-04_{short}" + (f"_{tag}" if tag else "")
    res = run.remote(MODEL, name)
    folder = os.path.join(HERE, "results", name)
    os.makedirs(folder, exist_ok=True)
    for name, text in res["files"].items():
        with open(os.path.join(folder, name), "w", newline="") as f:
            f.write(text)
    print("return code", res["returncode"], "| saved", sorted(res["files"]), "in", folder)
