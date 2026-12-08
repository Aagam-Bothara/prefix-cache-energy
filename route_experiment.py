"""
Two GPUs, one SGLang server on each, and the same RAG traffic routed four ways.

Earlier the saving from packing traffic onto fewer GPUs was assembled from single-card runs at
different rates. This measures it directly: both cards' energy counters are read over the same
window while one stream of requests is routed by a policy.

  spread      round robin: each GPU gets every second request
  affinity    by document: a request goes to the GPU chosen by a hash of its prompt's start, so
              each document is cached on one GPU only
  pack        everything to GPU 0; GPU 1 keeps its model loaded and waits
  pack-spill  GPU 0 unless it already has SPILL requests in flight, then GPU 1

Every (rate, window) block runs all policies back to back in random order, so the comparison is
paired. Energy is reported per request three ways: active (idle power of both cards subtracted),
total with both cards on, and total with the spare card released under `pack`.

Run on a machine with two GPUs, from the SGLang image:
  python route_experiment.py --workload workloads/rag.jsonl --rates 1,2 --csv results_route.csv
"""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time

import aiohttp

import harness

POLICIES = ("spread", "affinity", "pack", "pack-spill")
SPILL = 2                            # pack-spill: requests in flight on GPU 0 before using GPU 1
PORTS = (30000, 30001)
SETTLE = 4.0                         # seconds after the warm-up, so both cards are back at idle


def start_servers(model):
    procs = []
    for g, port in enumerate(PORTS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        log = open(f"server_gpu{g}.log", "w")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "sglang.launch_server", "--model-path", model, "--dtype", "bfloat16",
             "--port", str(port), "--schedule-policy", "fcfs", "--page-size", "1", "--chunked-prefill-size", "8192"],
            env=env, stdout=log, stderr=subprocess.STDOUT))
    return procs


async def wait_ready(urls, procs, timeout=1500):
    t0 = time.time()
    async with aiohttp.ClientSession() as s:
        for url, p in zip(urls, procs):
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"server for {url} died while loading; see server_gpu*.log")
                try:
                    async with s.get(f"{url}/health_generate", timeout=aiohttp.ClientTimeout(total=10)) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                if time.time() - t0 > timeout:
                    raise RuntimeError("servers did not come up in time")
                await asyncio.sleep(5)


def measure_idle(meters, seconds):
    e, t = [m.millijoules() for m in meters], time.time()
    time.sleep(seconds)
    dt = time.time() - t
    return [(m.millijoules() - e0) / 1000 / dt for m, e0 in zip(meters, e)]


def doc_key(ids):
    return int(hashlib.md5(json.dumps(ids[:256]).encode()).hexdigest(), 16)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


async def run_window(urls, meters, policy, reqs, rate, idle_w, tag, window):
    rng = random.Random(f"{policy}-{window}-{rate}")
    inflight = [0, 0]
    log = []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0, force_close=True)) as session:
        for url in urls:
            await harness.flush_cache(session, url)
        warm = [harness.UNIQUE_LO] + [rng.randint(harness.RAND_LO, harness.RAND_HI) for _ in range(63)]
        await asyncio.gather(*(harness.send(session, url, warm, 16) for url in urls))
        await asyncio.sleep(SETTLE)

        state0 = [m.gpu_state() for m in meters]
        e0, t0 = [m.millijoules() for m in meters], time.time()

        async def one(i, req):
            await asyncio.sleep(max(0.0, t0 + i / rate - time.time()))
            if policy == "spread":
                g = i % 2
            elif policy == "affinity":
                g = doc_key(req["input_ids"]) % 2
            elif policy == "pack":
                g = 0
            else:
                g = 0 if inflight[0] < SPILL else 1
            inflight[g] += 1
            sent = time.time()
            try:
                cached = await harness.send(session, urls[g], req["input_ids"], req["out"])
            finally:
                inflight[g] -= 1
            log.append({"gpu": g, "prompt": len(req["input_ids"]), "cached": cached, "out": req["out"],
                        "t_send": round(sent - t0, 4), "t_done": round(time.time() - t0, 4)})

        await asyncio.gather(*(one(i, r) for i, r in enumerate(reqs)))
        e1, t1 = [m.millijoules() for m in meters], time.time()
        state1 = [m.gpu_state() for m in meters]

    n, seconds = len(log), t1 - t0
    total = [(b - a) / 1000 for a, b in zip(e0, e1)]
    active = [tj - w * seconds for tj, w in zip(total, idle_w)]
    lat = [r["t_done"] - r["t_send"] for r in log]
    prompt, cached = sum(r["prompt"] for r in log), sum(r["cached"] for r in log)
    used = [sum(1 for r in log if r["gpu"] == g) for g in (0, 1)]
    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "window_id": f"{time.time_ns()}", "tag": tag,
        "policy": policy, "rate": rate, "window": window, "n_requests": n, "seconds": round(seconds, 3),
        "requests_gpu0": used[0], "requests_gpu1": used[1], "hit_rate": round(cached / prompt, 4),
        "total_j_gpu0": round(total[0], 2), "total_j_gpu1": round(total[1], 2),
        "idle_w_gpu0": round(idle_w[0], 2), "idle_w_gpu1": round(idle_w[1], 2),
        "active_j_gpu0": round(active[0], 2), "active_j_gpu1": round(active[1], 2),
        "active_j_per_req": round(sum(active) / n, 4),
        "total_j_per_req": round(sum(total) / n, 4),
        # what the window would cost if a card that served nothing were switched off
        "total_j_per_req_released": round(sum(tj for tj, u in zip(total, used) if u) / n, 4),
        "latency_mean_s": round(statistics.fmean(lat), 4), "latency_p50_s": round(pct(lat, 0.50), 4),
        "latency_p95_s": round(pct(lat, 0.95), 4), "latency_p99_s": round(pct(lat, 0.99), 4),
        "sm_mhz_start_gpu0": state0[0]["sm_mhz"], "sm_mhz_start_gpu1": state0[1]["sm_mhz"],
        "sm_mhz_end_gpu0": state1[0]["sm_mhz"], "sm_mhz_end_gpu1": state1[1]["sm_mhz"],
        "temp_end_gpu0": state1[0]["temp_c"], "temp_end_gpu1": state1[1]["temp_c"],
        "gpu0": meters[0].name, "gpu1": meters[1].name, "power_limit_w": state0[0]["power_limit_w"],
    }
    return row, log


def save_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--workload", default="workloads/rag.jsonl")
    p.add_argument("--rates", default="1,2", help="total requests per second across both GPUs")
    p.add_argument("--policies", default=",".join(POLICIES))
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="use only the first N requests of each window (smoke test)")
    p.add_argument("--idle-seconds", type=float, default=60)
    p.add_argument("--csv", default="results_route.csv")
    p.add_argument("--tag", default="route")
    p.add_argument("--require-hold", action="store_true", help="stop if the idle clock equals the full clock (no hold on this card)")
    args = p.parse_args()

    meters = [harness.NvmlEnergy(0), harness.NvmlEnergy(1)]
    for g, m in enumerate(meters):
        s = m.gpu_state()
        print(f"GPU {g}: {m.name}, limit {s['power_limit_w']:.0f} W", flush=True)
    urls = [f"http://localhost:{port}" for port in PORTS]
    procs = start_servers(args.model)
    try:
        await wait_ready(urls, procs)
        print(f"servers up {time.strftime('%H:%M:%S')}", flush=True)
        time.sleep(30)
        idle_w = measure_idle(meters, args.idle_seconds)
        clocks = [m.gpu_state()["sm_mhz"] for m in meters]
        full = [m.nv.nvmlDeviceGetMaxClockInfo(m.handle, m.nv.NVML_CLOCK_SM) for m in meters]
        print(f"idle with models loaded: {idle_w[0]:.1f} W and {idle_w[1]:.1f} W; idle clock {clocks} MHz, full clock {full} MHz", flush=True)
        holds = all(c < f - 100 for c, f in zip(clocks, full))
        print("these cards lower their clock when idle, so they have the hold" if holds
              else "at least one card idles at full clock: no hold expected on it", flush=True)
        if args.require_hold and not holds:
            print("STOPPING: --require-hold", flush=True)
            return

        windows = harness.load_workload(args.workload)
        policies = [x for x in args.policies.split(",") if x]
        rng = random.Random(0)
        for rate in [float(x) for x in args.rates.split(",")]:
            for w in sorted(windows)[:args.windows]:
                reqs = windows[w][:args.limit] if args.limit else windows[w]
                order = policies[:]
                rng.shuffle(order)
                for policy in order:
                    row, log = await run_window(urls, meters, policy, reqs, rate, idle_w, args.tag, w)
                    save_row(args.csv, row)
                    with open(args.csv.removesuffix(".csv") + "_requests.jsonl", "a") as f:
                        for r in log:
                            f.write(json.dumps({"window_id": row["window_id"], **r}) + "\n")
                    print(f"  rate {rate:g}/s window {w} {policy:<10} active {row['active_j_per_req']:6.1f} J/req "
                          f"(GPU0 {row['requests_gpu0']:>3} req, GPU1 {row['requests_gpu1']:>3}), hits {100 * row['hit_rate']:.0f}%, "
                          f"p95 {row['latency_p95_s'] * 1000:.0f} ms", flush=True)
        idle_end = measure_idle(meters, 30)
        print(f"idle at the end: {idle_end[0]:.1f} W and {idle_end[1]:.1f} W (start {idle_w[0]:.1f}, {idle_w[1]:.1f})", flush=True)
        print(f"ALL_DONE {time.strftime('%H:%M:%S')}", flush=True)
    finally:
        for pr in procs:
            pr.terminate()


if __name__ == "__main__":
    asyncio.run(main())
