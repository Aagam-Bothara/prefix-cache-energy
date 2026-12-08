"""
Run route_experiment.py on two Modal GPUs and save the results under results/.

  RT_GPU=A100-40GB:2 modal run route_modal.py --limit 12 --windows 1 --tag smoke   # smoke test
  RT_GPU=A100-40GB:2 modal run route_modal.py                                      # RAG, about 45 minutes
  RT_GPU=A100-40GB:2 modal run route_modal.py --workload agent --tag agent         # the agent workload
  RT_GPU=A100-40GB:2 modal run route_modal.py --seed 1 --tag rag_seed1             # three new RAG windows

Use `modal run --detach` for long runs: the app then survives a dropped local connection, and the
results are in the volume under out/<run name> (modal volume get prefix-cache-hf out/<run name> <dir>).
"""
import os

import modal

GPU = os.environ.get("RT_GPU", "A100-40GB:2")
HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("route-experiment")
image = (modal.Image.from_registry("lmsysorg/sglang:v0.5.21", add_python="3.11")
         .entrypoint([])
         .add_local_file(os.path.join(HERE, "harness.py"), "/root/exp/harness.py")
         .add_local_file(os.path.join(HERE, "route_experiment.py"), "/root/exp/route_experiment.py")
         .add_local_file(os.path.join(HERE, "make_workloads.py"), "/root/exp/make_workloads.py")
         .add_local_file(os.path.join(HERE, "workloads", "rag.jsonl"), "/root/exp/workloads/rag.jsonl")
         .add_local_file(os.path.join(HERE, "workloads", "agent.jsonl"), "/root/exp/workloads/agent.jsonl"))
cache = modal.Volume.from_name("prefix-cache-hf", create_if_missing=True)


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


@app.function(image=image, gpu=GPU, cpu=8.0, memory=49152, timeout=3 * 3600, volumes={"/cache": cache})
def run(rates: str, policies: str, windows: int, limit: int, require_hold: bool, workload: str, seed: int, name: str):
    import glob
    import subprocess
    env = dict(os.environ, HF_HOME="/cache/hf", PATH="/opt/sglang/bin:" + os.environ["PATH"])
    print(subprocess.run("nvidia-smi --query-gpu=index,name,driver_version,power.limit --format=csv,noheader",
                         shell=True, capture_output=True, text=True).stdout, flush=True)
    folder = "workloads"
    if seed:                      # seed 0 is the shipped file; any other seed builds new windows here
        folder = f"workloads_seed{seed}"
        subprocess.run(["/opt/sglang/bin/python", "make_workloads.py", "--out-dir", folder, "--seed", str(seed)],
                       cwd="/root/exp", env=env, check=True)
    cmd = ["/opt/sglang/bin/python", "route_experiment.py", "--workload", f"{folder}/{workload}.jsonl",
           "--rates", rates, "--windows", str(windows), "--limit", str(limit), "--csv", "results_route.csv",
           "--tag", f"route-{workload}-seed{seed}"]
    if policies:
        cmd += ["--policies", policies]
    if require_hold:
        cmd.append("--require-hold")
    rc = _run_synced(cmd, "/root/exp", env, ["/root/exp/results_route*", "/root/exp/server_gpu*.log"], f"/cache/out/{name}")
    out = {"returncode": rc, "files": {}}
    for path in glob.glob("/root/exp/results_route*") + glob.glob("/root/exp/server_gpu*.log"):
        with open(path, errors="replace") as f:
            text = f.read()
        out["files"][os.path.basename(path)] = text if not path.endswith(".log") else text[-6000:]
    return out


@app.local_entrypoint()
def main(rates: str = "1,2", policies: str = "", windows: int = 3, limit: int = 0, tag: str = "",
         require_hold: bool = True, workload: str = "rag", seed: int = 0):
    name = "route_2026-12-04" + (f"_{tag}" if tag else "")
    res = run.remote(rates, policies, windows, limit, require_hold, workload, seed, name)
    folder = os.path.join(HERE, "results", name)
    os.makedirs(folder, exist_ok=True)
    for name, text in res["files"].items():
        with open(os.path.join(folder, name), "w", newline="") as f:
            f.write(text)
    print("return code", res["returncode"], "| saved", sorted(res["files"]), "in", folder)
