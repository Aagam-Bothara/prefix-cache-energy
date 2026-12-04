"""
Does the GPU's NVML energy counter miss energy between its refreshes?

NVML refreshes the energy counter about every 100 ms. Yang et al. report that on some GPUs the
power reading covers only part of each refresh period. If the energy counter had the same gap, a
load that repeats at the refresh period would read differently depending on where in the period
it falls. That would matter here: a fixed-rate replay at 1 request/s repeats every ten refreshes.

This test needs no external meter. It runs a square-wave GPU load on a fixed time grid and
shifts only its phase against the sensor's clock. The true energy is the same at every phase, so
any change in what the counter reports is sensor error.

  resonant        load period = the counter's refresh period, half on, ten phases
  half            load period = half the refresh period, half on, ten phases
  control         load period = 1.3 refresh periods (cannot lock to the sensor): the noise level
  replay          0.27 refresh-periods-of-ten busy, i.e. the shape of a RAG replay at 1 request/s
  replay_control  the same shape at a period of 10.37 refreshes

Needs a CUDA GPU, torch and nvidia-ml-py. Run directly (python counter_check.py --out x.json) or
through counter_check_modal.py.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import tempfile
import time

NVML_FI_DEV_POWER_INSTANT = 186
now = time.monotonic                 # CLOCK_MONOTONIC on Linux: the same clock in both processes


def poller(path, stop, interval):
    """Separate process: log the energy counter every `interval` s, the power readings every fifth poll."""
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
            if i % 5 == 0:
                pw = nv.nvmlDeviceGetPowerUsage(h)
                inst = nv.nvmlDeviceGetFieldValues(h, [NVML_FI_DEV_POWER_INSTANT])[0].value.uiVal if has_inst else ""
                f.write(f"{t:.6f},{mj},{pw},{inst}\n")
            else:
                f.write(f"{t:.6f},{mj},,\n")
            i += 1
            if i % 50 == 0:
                f.flush()
            time.sleep(interval)


def read_log(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) == 4 and p[0] and p[1]:
                rows.append((float(p[0]), int(p[1]), int(p[2]) if p[2] else None, int(p[3]) if p[3] else None))
    return rows


def update_events(rows):
    """(time, counter) at each poll where the counter's value changed."""
    ev, prev = [], None
    for t, mj, _, _ in rows:
        if prev is not None and mj != prev:
            ev.append((t, mj))
        prev = mj
    return ev


def window_power(ev, t0, t1, period, refresh):
    """Mean power from the counter over a whole number of load periods inside [t0, t1], with both
    ends on counter updates."""
    inside = [e for e in ev if t0 <= e[0] <= t1]
    if len(inside) < 3:
        return None
    first = inside[0]
    m = int((inside[-1][0] - first[0]) / period + 1e-6)
    while m > 0:
        target = first[0] + m * period
        last = min(inside, key=lambda e: abs(e[0] - target))
        if abs(last[0] - target) <= 0.6 * refresh:
            return {"watts": (last[1] - first[1]) / 1000 / (last[0] - first[0]), "seconds": last[0] - first[0],
                    "updates": sum(1 for e in inside if first[0] < e[0] <= last[0])}
        m -= 1
    return None


def run(quick=False, tests="", passes=1):
    import pynvml as nv
    import torch

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    path = os.path.join(tempfile.mkdtemp(), "poll.csv")
    proc = ctx.Process(target=poller, args=(path, stop, 0.002))
    proc.start()

    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    name = nv.nvmlDeviceGetName(h)
    name = name.decode() if isinstance(name, bytes) else name
    driver = nv.nvmlSystemGetDriverVersion()
    driver = driver.decode() if isinstance(driver, bytes) else driver
    try:
        limit_w = nv.nvmlDeviceGetPowerManagementLimit(h) / 1000
    except Exception:
        limit_w = None
    print(f"GPU {name}, driver {driver}, power limit {limit_w} W", flush=True)

    dev = torch.device("cuda")
    for n in (4096, 3072, 2048, 1024):                 # one multiply should take a few ms at most
        a = torch.randn(n, n, device=dev, dtype=torch.float16)
        for _ in range(5):
            torch.mm(a, a)
        torch.cuda.synchronize()
        t = now()
        for _ in range(20):
            torch.mm(a, a)
            torch.cuda.synchronize()
        op_ms = (now() - t) / 20 * 1000
        if op_ms <= 2.5:
            break
    print(f"load: {n}x{n} half-precision multiply, {op_ms:.2f} ms each", flush=True)

    def burn(until):
        ops = 0
        while now() < until:
            torch.mm(a, a)
            torch.cuda.synchronize()
            ops += 1
        return ops

    def wait(until):
        d = until - now()
        if d > 0.002:
            time.sleep(d - 0.001)
        while now() < until:
            pass

    # warm up, then a steady load: gives the full-load power and the counter's refresh period
    warm, steady = (5, 8) if quick else (20, 20)
    burn(now() + warm)
    s0 = now()
    burn(s0 + steady)
    s1 = now()
    time.sleep(0.3)
    ev = [e for e in update_events(read_log(path)) if s0 <= e[0] <= s1]
    gaps = [b[0] - a_[0] for a_, b in zip(ev, ev[1:])]
    refresh = (ev[-1][0] - ev[0][0]) / (len(ev) - 1) if len(ev) > 2 else 0.0
    locked = 0.02 < refresh < 0.5
    T = refresh if locked else 0.1
    print(f"counter refresh: {refresh * 1000:.3f} ms mean over {len(ev)} updates "
          f"(median gap {statistics.median(gaps) * 1000:.1f} ms, min {min(gaps) * 1000:.1f}, max {max(gaps) * 1000:.1f})"
          + ("" if locked else "; not a ~100 ms sensor, using 100 ms for the test periods"), flush=True)

    epoch = now()
    marks = []

    def pattern(test, period, busy, phase, settle, dur):
        t_a = now()
        t_end = t_a + settle + dur
        k = math.ceil((t_a - epoch - phase) / period)
        ops, busy_s, late = 0, 0.0, 0.0                # what the load generator actually delivered
        while True:
            s = epoch + phase + k * period
            if s + busy > t_end:
                break
            wait(s)
            b0 = now()
            done = burn(s + busy)
            if s >= t_a + settle:
                ops += done
                busy_s += now() - b0
                late = max(late, b0 - s)
            k += 1
        wait(t_end)
        marks.append({"test": test, "period": period, "busy": busy, "phase": phase, "t0": t_a + settle, "t1": t_end,
                      "ops": ops, "busy_s": busy_s, "late": late})

    rng = random.Random(0)
    nph = 3 if quick else 10
    plan = [("resonant", T, T / 2, T, 8), ("half", T / 2, T / 4, T / 2, 6), ("control", 1.3 * T, 0.65 * T, 1.3 * T, 8),
            ("replay", 10 * T, 2.7 * T, T, 20), ("replay_control", 10.37 * T, 2.7 * T, 10.37 * T, 20),
            # beat: a period 0.2% off the refresh, so the load slides through every phase once per
            # 500 cycles (about 50 s). One long run, read from the raw counter log; only on request.
            ("beat", 1.002 * T, 0.501 * T, 0.0, 150)]
    want = [t for t in tests.split(",") if t]
    for test, period, busy, span, dur in plan:
        if (want and test not in want) or (test == "beat" and "beat" not in want):
            continue
        dur = dur / 3 if quick else dur
        for _ in range(1 if test == "beat" else passes):   # each pass visits the phases in a new random order,
            phases = [0.0] if test == "beat" else [span * i / nph for i in range(nph)]
            rng.shuffle(phases)                        # so slow drift (temperature) is not read as a phase effect
            for ph in phases:
                pattern(test, period, busy, ph, 1.5 if period < 0.5 else 2.0, dur)
        print(f"  {test}: {nph} phases x {passes} done", flush=True)

    time.sleep(8)
    idle0, idle1 = now() - 4, now()
    stop.set()
    proc.join(10)

    rows = read_log(path)
    ev = update_events(rows)
    polls = [b[0] - a_[0] for a_, b in zip(rows, rows[1:])]

    def sampled(t0, t1, col):
        v = [r[col] for r in rows if t0 <= r[0] <= t1 and r[col] is not None]
        return sum(v) / len(v) / 1000 if v else None

    def level(t0, t1):
        inside = [e for e in ev if t0 <= e[0] <= t1]
        return (inside[-1][1] - inside[0][1]) / 1000 / (inside[-1][0] - inside[0][0]) if len(inside) > 2 else None

    runs = []
    for m in marks:
        w = window_power(ev, m["t0"], m["t1"], m["period"], T)
        runs.append({"test": m["test"], "period_ms": m["period"] * 1000, "busy_ms": m["busy"] * 1000,
                     "phase_ms": m["phase"] * 1000, "counter_w": w and w["watts"], "seconds": w and w["seconds"],
                     "power_draw_w": sampled(m["t0"], m["t1"], 2), "power_instant_w": sampled(m["t0"], m["t1"], 3),
                     # the load actually delivered: if these are steady, a change in counter_w is the sensor's
                     "ops_per_s": m["ops"] / (m["t1"] - m["t0"]), "busy_frac": m["busy_s"] / (m["t1"] - m["t0"]),
                     "late_max_ms": m["late"] * 1000})
    summary = {}
    for test in dict.fromkeys(r["test"] for r in runs):
        row = {}
        for col in ("counter_w", "power_draw_w", "power_instant_w", "ops_per_s", "busy_frac"):
            v = [r[col] for r in runs if r["test"] == test and r[col] is not None]
            if len(v) > 1:
                row[col] = {"n": len(v), "mean": statistics.fmean(v), "min": min(v), "max": max(v),
                            "spread_pct": 100 * (max(v) - min(v)) / statistics.fmean(v),
                            "sd_pct": 100 * statistics.stdev(v) / statistics.fmean(v)}
        summary[test] = row
    out = {"gpu": name, "driver": driver, "power_limit_w": limit_w, "quick": quick,
           "load": {"n": n, "op_ms": op_ms}, "poll_ms": {"median": statistics.median(polls) * 1000, "max": max(polls) * 1000},
           "refresh_ms": {"mean": refresh * 1000, "median_gap": statistics.median(gaps) * 1000, "min_gap": min(gaps) * 1000,
                          "max_gap": max(gaps) * 1000, "updates": len(gaps) + 1, "used_for_periods": T * 1000},
           "full_load_w": level(s0, s1), "idle_w": level(idle0, idle1), "runs": runs, "summary": summary,
           # raw log for offline checks: every counter update (seconds since the tests began, mJ),
           # each run's window, and any gap of over 50 ms in the polling itself
           "events": [[round(t - epoch, 4), mj] for t, mj in ev if t >= epoch],
           "windows": [[m["test"], round(m["phase"] * 1000, 2), round(m["t0"] - epoch, 4), round(m["t1"] - epoch, 4)] for m in marks],
           "poll_stalls": [[round(a_[0] - epoch, 3), round((b[0] - a_[0]) * 1000, 1)] for a_, b in zip(rows, rows[1:])
                           if b[0] - a_[0] > 0.05 and a_[0] >= epoch]}
    report(out)
    return out


def report(out):
    print(f"\n{out['gpu']}: full load {out['full_load_w']:.1f} W, idle {out['idle_w'] and round(out['idle_w'], 1)} W, "
          f"counter refresh {out['refresh_ms']['mean']:.3f} ms, polled every {out['poll_ms']['median']:.2f} ms")
    print(f"  {'test':<15} {'reading':<16} {'n':>3} {'mean':>8} {'min':>8} {'max':>8} {'spread':>8} {'sd':>7}")
    for test, row in out["summary"].items():
        for col, s in row.items():
            print(f"  {test:<15} {col:<16} {s['n']:>3} {s['mean']:>8.2f} {s['min']:>8.2f} {s['max']:>8.2f} "
                  f"{s['spread_pct']:>7.2f}% {s['sd_pct']:>6.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--tests", default="", help="comma-separated subset, e.g. resonant,replay")
    ap.add_argument("--passes", type=int, default=1, help="times to visit every phase, each in a new order")
    args = ap.parse_args()
    res = run(args.quick, args.tests, args.passes)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
