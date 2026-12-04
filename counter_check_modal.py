"""
Run counter_check.py on a Modal GPU and save the result under results/.

  CC_GPU=A100-80GB modal run counter_check_modal.py            # about 10 minutes
  CC_GPU=T4 modal run counter_check_modal.py --quick           # 1-minute smoke test
  CC_GPU=A100-80GB modal run counter_check_modal.py --tests resonant,replay --passes 3 --tag repeat
"""
import json
import os

import modal

GPU = os.environ.get("CC_GPU", "A100-80GB")
app = modal.App("counter-check")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "nvidia-ml-py", "numpy")
         .add_local_python_source("counter_check"))


@app.function(image=image, gpu=GPU, cpu=4.0, timeout=1800)   # reserved cores: the load must not be throttled
def check(quick: bool = False, tests: str = "", passes: int = 1):
    import counter_check
    return counter_check.run(quick, tests, passes)


@app.local_entrypoint()
def main(quick: bool = False, out: str = "", tests: str = "", passes: int = 1, tag: str = ""):
    res = check.remote(quick, tests, passes)
    import counter_check
    counter_check.report(res)
    here = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(here, "results", "counter_check_2026-11-30")
    os.makedirs(folder, exist_ok=True)
    path = out or os.path.join(folder, f"counter_check_{GPU.lower()}{'_quick' if quick else ''}{'_' + tag if tag else ''}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", path)
