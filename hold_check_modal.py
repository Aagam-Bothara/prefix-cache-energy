"""
Run hold_check.py on a Modal GPU and save the result under results/.

  HC_GPU=A100-80GB modal run hold_check_modal.py        # about 4 minutes
  HC_GPU=T4 modal run hold_check_modal.py --quick       # smoke test
"""
import json
import os

import modal

GPU = os.environ.get("HC_GPU", "A100-80GB")
app = modal.App("hold-check")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "nvidia-ml-py", "numpy")
         .add_local_python_source("hold_check"))


@app.function(image=image, gpu=GPU, cpu=4.0, timeout=1200)
def check(quick: bool = False):
    import hold_check
    return hold_check.run(quick)


@app.local_entrypoint()
def main(quick: bool = False, tag: str = ""):
    res = check.remote(quick)
    import hold_check
    hold_check.report(res)
    here = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(here, "results", "hold_check_2026-12-01")
    os.makedirs(folder, exist_ok=True)
    name = f"hold_{GPU.lower().replace('!', '')}{'_quick' if quick else ''}{'_' + tag if tag else ''}.json"
    with open(os.path.join(folder, name), "w") as f:
        json.dump(res, f, indent=1)
    print("saved", os.path.join(folder, name))
