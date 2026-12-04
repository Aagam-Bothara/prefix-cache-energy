"""
Does this GPU keep drawing extra power after a burst of work ends? (The "hold" found on the A100.)

No model server is needed, so it runs on any CUDA GPU in a few minutes: a synthetic load (matrix
multiplies) runs for a short burst, then the GPU is left alone for 7 s while power, the energy
counter and the SM clock are sampled. Repeated bursts are averaged into a profile of power
against time since the burst ended.

  hold_w     power in the first second after a burst, minus power once it has settled
  t_half_s   when the power has fallen halfway to the settled level
  hold_j     energy above the settled level from 0.2 s after the burst on

Polling rate matters. Reading NVML hundreds of times a second keeps an A100 at full clock, so
the hold never ends and the test reports "no hold" (seen on a RunPod A100 at 2 ms polling). The
default here is one round of readings every 50 ms; HC_POLL_S changes it.

It also tries to lock the GPU clock (nvidia-smi -lgc). Rented and sandboxed GPUs normally refuse;
where it is allowed, the bursts are repeated with the clock locked, which tests the cause directly.

Needs torch and nvidia-ml-py. Run directly, or through hold_check_modal.py.
"""
import argparse
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import tempfile
import time

NVML_FI_DEV_POWER_INSTANT = 186
now = time.monotonic
QUIET = 7.0                          # seconds left alone after each burst
POLL_S = float(os.environ.get("HC_POLL_S", "0.05"))


def poller(path, stop):
    import pynvml as nv
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    try:
        has_inst = nv.nvmlDeviceGetFieldValues(h, [NVML_FI_DEV_POWER_INSTANT])[0].nvmlReturn == nv.NVML_SUCCESS
    except Exception:
        has_inst = False
    with open(path, "w") as f:
        i = 0
        while not stop.is_set():
            t = now()
            mj = nv.nvmlDeviceGetTotalEnergyConsumption(h)
            pw = nv.nvmlDeviceGetPowerUsage(h)
            inst = nv.nvmlDeviceGetFieldValues(h, [NVML_FI_DEV_POWER_INSTANT])[0].value.uiVal if has_inst else ""
            try:
                mhz = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
            except Exception:
                mhz = ""
            f.write(f"{t:.6f},{mj},{pw},{inst},{mhz}\n")
            i += 1
            if i % 20 == 0:
                f.flush()
            time.sleep(POLL_S)


def read_log(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) == 5 and p[0] and p[1]:
                rows.append((float(p[0]), int(p[1]), int(p[2]), int(p[3]) if p[3] else None, int(p[4]) if p[4] else None))
    return rows


def profile(rows, ends, col, width=0.1, tmax=QUIET - 0.3):
    """Mean of a sampled column against time since the burst ended, over all bursts."""
    nb = int(round(tmax / width))
    tot, cnt = [0.0] * nb, [0] * nb
    for e in ends:
        for r in rows:
            dt = r[0] - e
            if 0 <= dt < tmax and r[col] is not None:
                k = int(dt / width)
                tot[k] += r[col]
                cnt[k] += 1
    return [round(tot[k] / cnt[k], 2) if cnt[k] else None for k in range(nb)]


def counter_profile(rows, ends, width=0.1, tmax=QUIET - 0.3):
    """Power from the energy counter (W) against time since the burst ended."""
    ev, prev = [], None
    for r in rows:
        if prev is not None and r[1] != prev[1]:
            ev.append((r[0], r[1]))
        prev = r
    nb = int(round(tmax / width))
    tot, cnt = [0.0] * nb, [0.0] * nb
    for e in ends:
        for a, b in zip(ev, ev[1:]):
            mid = (a[0] + b[0]) / 2 - e
            if 0 <= mid < tmax and b[0] > a[0]:
                k = int(mid / width)
                tot[k] += (b[1] - a[1]) / 1000
                cnt[k] += b[0] - a[0]
    return [round(tot[k] / cnt[k], 2) if cnt[k] else None for k in range(nb)]


def summarize(prof, width=0.1):
    t = [(k + 0.5) * width for k in range(len(prof))]
    pick = lambda lo, hi: [p for x, p in zip(t, prof) if lo <= x < hi and p is not None]
    early, late = pick(0.3, 1.0), pick(4.0, 6.5)
    if not early or not late:
        return None
    e, l = statistics.fmean(early), statistics.fmean(late)
    hold = e - l
    half = next((x for x, p in zip(t, prof) if x >= 0.3 and p is not None and p < l + hold / 2), None)
    joules = sum((p - l) * width for x, p in zip(t, prof) if x >= 0.2 and p is not None)
    return {"early_w": round(e, 1), "settled_w": round(l, 1), "hold_w": round(hold, 1),
            "t_half_s": round(half, 2) if half is not None and hold >= 5 else None, "hold_j": round(joules, 1),
            "has_hold": hold >= 5}


def run(quick=False):
    import pynvml as nv
    import torch

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    path = os.path.join(tempfile.mkdtemp(), "poll.csv")
    proc = ctx.Process(target=poller, args=(path, stop))
    proc.start()

    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    dec = lambda s: s.decode() if isinstance(s, bytes) else s
    name, driver = dec(nv.nvmlDeviceGetName(h)), dec(nv.nvmlSystemGetDriverVersion())
    try:
        limit_w = nv.nvmlDeviceGetPowerManagementLimit(h) / 1000
    except Exception:
        limit_w = None
    print(f"GPU {name}, driver {driver}, power limit {limit_w} W", flush=True)

    dev = torch.device("cuda")
    for n in (4096, 3072, 2048, 1024):
        a = torch.randn(n, n, device=dev, dtype=torch.float16)
        for _ in range(5):
            torch.mm(a, a)
        torch.cuda.synchronize()
        t = now()
        for _ in range(20):
            torch.mm(a, a)
            torch.cuda.synchronize()
        if (now() - t) / 20 * 1000 <= 2.5:
            break

    def burn(seconds):
        end = now() + seconds
        while now() < end:
            torch.mm(a, a)
            torch.cuda.synchronize()
        return now()

    def bursts(length, count):
        ends = []
        for _ in range(count):
            ends.append(burn(length))
            time.sleep(QUIET)
        return ends

    burn(5 if quick else 15)                         # warm up
    time.sleep(10 if quick else 40)                  # long rest: the deep-idle level
    idle0, idle1 = now() - (5 if quick else 15), now()
    count = 3 if quick else 8
    marks = {"0.3": bursts(0.3, count), "1.0": bursts(1.0, count)}

    # Try to lock the clock at its current maximum. Reset it whatever happens.
    lock = {"tried": False, "ok": False, "message": ""}
    try:
        mhz_max = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)
        lock["tried"] = True
        r = subprocess.run(["nvidia-smi", "-lgc", f"{mhz_max},{mhz_max}"], capture_output=True, text=True, timeout=30)
        lock["message"] = (r.stdout + r.stderr).strip()[:300]
        lock["ok"] = r.returncode == 0 and "not supported" not in lock["message"].lower() and "denied" not in lock["message"].lower()
        if lock["ok"]:
            time.sleep(3)
            marks["1.0 locked"] = bursts(1.0, count)
    except Exception as e:                           # no nvidia-smi, or NVML refuses
        lock["message"] = repr(e)[:300]
    finally:
        try:
            subprocess.run(["nvidia-smi", "-rgc"], capture_output=True, text=True, timeout=30)
        except Exception:
            pass
    stop.set()
    proc.join(10)

    rows = read_log(path)
    idle_rows = [r for r in rows if idle0 <= r[0] <= idle1]
    idle_w = (idle_rows[-1][1] - idle_rows[0][1]) / 1000 / (idle_rows[-1][0] - idle_rows[0][0])
    idle_mhz = statistics.fmean(r[4] for r in idle_rows if r[4] is not None) if any(r[4] for r in idle_rows) else None
    polls = [b[0] - a_[0] for a_, b in zip(rows, rows[1:])]
    out = {"gpu": name, "driver": driver, "power_limit_w": limit_w, "quick": quick, "idle_w": round(idle_w, 1),
           "idle_sm_mhz": idle_mhz and round(idle_mhz), "poll_ms": round(statistics.median(polls) * 1000, 1),
           "perf_boost_disabled": os.environ.get("CUDA_DISABLE_PERF_BOOST", "") == "1",
           "lock": lock, "bin_s": 0.1, "bursts": {}}
    for key, ends in marks.items():
        counter = counter_profile(rows, ends)
        above = [None if p is None else round(p - idle_w, 2) for p in counter]
        out["bursts"][key] = {"n": len(ends), "counter_w_above_idle": above,
                              "instant_w": profile(rows, ends, 3), "power_w": profile(rows, ends, 2),
                              "sm_mhz": profile(rows, ends, 4), "summary": summarize(counter)}
    report(out)
    return out


def report(out):
    print(f"\n{out['gpu']} (limit {out['power_limit_w']} W): deep idle {out['idle_w']} W at {out['idle_sm_mhz']} MHz; "
          f"clock lock {'allowed' if out['lock']['ok'] else 'refused'}; polled every {out['poll_ms']} ms"
          + ("; CUDA_DISABLE_PERF_BOOST=1" if out.get("perf_boost_disabled") else ""))
    for key, b in out["bursts"].items():
        s = b["summary"]
        mhz = [m for m in b["sm_mhz"] if m is not None]
        if s:
            print(f"  burst {key:>10} s x{b['n']}: {s['early_w'] - out['idle_w']:+6.1f} W above idle at 0.3-1.0 s, "
                  f"{s['settled_w'] - out['idle_w']:+6.1f} W once settled; hold {s['hold_w']:5.1f} W, "
                  f"half-way at {s['t_half_s']} s, {s['hold_j']:5.1f} J; clock {max(mhz):.0f} -> {mhz[-1]:.0f} MHz"
                  + ("" if s["has_hold"] else "   (no hold)"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = run(args.quick)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
