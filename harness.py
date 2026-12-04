"""
Energy harness for the CS555 prefix-caching study.

What it measures: average GPU energy per request for one of three conditions,
over a "window" of many requests, with the server's prefix cache in a known state.

  off   server started with --disable-radix-cache. Every request recomputes the prefix.
  miss  cache on, but each request's prefix starts with a token no other request has,
        so nothing can be reused. Same token counts as `hit`, so miss-vs-hit isolates reuse.
  hit   cache on, every request shares the exact same prefix.
Every window, in every mode, starts with one uncounted warm-up request; in `hit` it is also
what puts the prefix in the cache.

Commands:
  check   send 5 requests per mode and print cached_tokens (run this first on a new server)
  idle    measure idle power with the model loaded
  sweep   run a shuffled grid of windows and append one CSV row per window
  replay  replay held-out workloads (from make_workloads.py) with fixed-rate or Poisson
          arrivals; one CSV row per window, plus every request's token counts in a JSONL file

Options for the gap experiments (off by default, so earlier runs are reproduced exactly):
  --think     sweep: seconds each client waits after a response before sending again, so
              the window includes idle gaps like low-rate traffic does
  --prefixes  sweep: number of distinct shared prefixes, picked Zipf-weighted per request
              like the RAG workload's documents; every one gets its own warm-up
  --trace     sweep and replay: sample the energy counter, power and SM clock every this
              many seconds, written to <csv>_trace.csv, to see the power between requests
  --source    sweep: random (default) and/or text. text takes the shared prefixes from real
              documents in --text-file (a make_workloads.py JSONL, same tokenizer as the
              model), since power depends partly on the numbers being multiplied
With any of them on, sweep rows gain think, prefixes, source and window_id columns, and every
request's timing goes to <csv>_requests.jsonl, so write those runs to a new CSV.

Example (cache-on server):  python harness.py sweep --modes miss,hit --L 0,512,2048,8192
Example (cache-off server): python harness.py sweep --modes off --L 0,512,2048,8192
Example (gap test):         python harness.py sweep --modes hit --L 5440 --out 21 --think 0,0.7 \\
                                --prefixes 1,20 --trace 0.02 --csv results_gapstest.csv
"""
import argparse
import asyncio
import csv
import json
import os
import random
import socket
import threading
import time
import urllib.request

import aiohttp

# Prompts are random token IDs rather than text. That way the prefix length is exactly L
# tokens, and no chat template sneaks in shared tokens that would get cached by accident.
# IDs below 100k are ordinary tokens in both the Qwen and Llama vocabularies.
RAND_LO, RAND_HI = 1000, 20000        # filler tokens for prefixes and suffixes
UNIQUE_LO, UNIQUE_HI = 20001, 99999   # one per request, never used as filler so it can't collide
NVML_FI_DEV_POWER_INSTANT = 186       # nvml.h field ID; older pynvml builds don't name it


# ----------------------------------------------------------------------------- energy
class NvmlEnergy:
    """Reads the GPU's own cumulative energy counter (millijoules since driver load).

    Reading a cumulative counter at the start and end of a window beats sampling
    power and integrating it, since there's no sampling rate to pick and no gaps.
    """

    def __init__(self, gpu_index):
        import pynvml
        pynvml.nvmlInit()
        self.nv = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        name = pynvml.nvmlDeviceGetName(self.handle)
        self.name = name.decode() if isinstance(name, bytes) else name  # older bindings return bytes
        # On A100s the plain power reading may be a 1 s average, too slow for a tail after a
        # request that lasts a fraction of a second. Newer drivers also offer an instant reading.
        try:
            v = pynvml.nvmlDeviceGetFieldValues(self.handle, [NVML_FI_DEV_POWER_INSTANT])[0]
            self.has_instant = v.nvmlReturn == pynvml.NVML_SUCCESS
        except Exception:
            self.has_instant = False

    def millijoules(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    def watts(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.handle) / 1000

    def gpu_state(self):
        # Logged per window because on a rented GPU I can't lock clocks or the power limit,
        # so I need to be able to spot a window that ran throttled or hot after the fact.
        nv, h = self.nv, self.handle
        return {
            "sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            "power_limit_w": nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
            # The SGLang server is one process, so anything beyond that is someone else's.
            "other_procs": max(0, len(nv.nvmlDeviceGetComputeRunningProcesses(h)) - 1),
        }

    def sample(self):
        # One trace point. Power comes from differencing the counter later; the two power
        # readings are logged to show how much each one smooths.
        nv, h = self.nv, self.handle
        point = {"mj": nv.nvmlDeviceGetTotalEnergyConsumption(h),
                 "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000,
                 "power_instant_w": "",
                 "sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)}
        if self.has_instant:
            v = nv.nvmlDeviceGetFieldValues(h, [NVML_FI_DEV_POWER_INSTANT])[0]
            if v.nvmlReturn == nv.NVML_SUCCESS:
                point["power_instant_w"] = v.value.uiVal / 1000
        return point


class MockEnergy:
    """Fake counter served by mock_server.py, so the harness can be tested without a GPU."""

    name = "mock"

    def __init__(self, url):
        self.url = url

    def millijoules(self):
        with urllib.request.urlopen(f"{self.url}/mock_energy") as resp:
            return json.load(resp)["energy_mJ"]

    def watts(self):
        return None  # the mock only has the counter, so there's nothing to cross-check

    def gpu_state(self):
        return {"sm_mhz": "", "temp_c": "", "power_limit_w": "", "other_procs": ""}

    def sample(self):
        return {"mj": self.millijoules(), "power_w": "", "power_instant_w": "", "sm_mhz": ""}


class Tracer:
    """Samples the meter every `interval` seconds in a background thread while a window runs.

    The window's energy still comes from the counter at its two ends; the trace is only for
    seeing where in time that energy went, e.g. how long power stays up after a request.
    NVML calls release the GIL, so sampling doesn't hold up the asyncio client.
    """

    def __init__(self, meter, interval):
        self.meter, self.interval = meter, interval
        self.points = []
        self.stopped = threading.Event()

    def start(self, t0):
        self.t0 = t0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        due = time.time()
        while not self.stopped.is_set():
            t = time.time() - self.t0
            self.points.append({"t": round(t, 4), **self.meter.sample()})
            due += self.interval
            self.stopped.wait(max(0.0, due - time.time()))

    def stop(self):
        self.stopped.set()
        self.thread.join()
        return self.points


# ----------------------------------------------------------------------------- prompts
def shared_prefix(L, seed):
    # Seeded by L so `off`, `miss` and `hit` all see the same prefix tokens for a given length.
    rng = random.Random(seed * 100_003 + L)
    return [rng.randint(RAND_LO, RAND_HI) for _ in range(L)]


def text_pool(path):
    # Real-text tokens for --source text: every distinct prompt in a workload file, one after
    # another. Prompts with the same first 300 tokens share a document, so only one is kept.
    pool, seen = [], set()
    with open(path) as f:
        for line in f:
            ids = json.loads(line)["input_ids"]
            if tuple(ids[:300]) not in seen:
                seen.add(tuple(ids[:300]))
                pool += ids
    return pool


def text_prefix(pool, L, seed):
    # Same seeding as shared_prefix, so a given L and seed always picks the same stretch of text.
    if L > len(pool):
        raise ValueError(f"--text-file has {len(pool)} tokens, fewer than L={L}")
    start = random.Random(seed * 100_003 + L).randrange(len(pool) - L + 1)
    return pool[start:start + L]


def build_prompt(mode, prefix, suffix_len, rng, req_id):
    # The radix cache matches from the first token onward, so whatever has to differ between
    # requests must differ at the very first token where it starts. Random filler isn't
    # enough there, since with hundreds of requests per window two of them will pick the same
    # first token by chance and get a 1-token cache hit. A per-request ID token fixes that.
    marker = UNIQUE_LO + req_id
    prompt = list(prefix)
    if mode == "miss" and prompt:
        prompt[0] = marker               # breaks the match at position 0, keeps the length at L
    suffix = [marker] + [rng.randint(RAND_LO, RAND_HI) for _ in range(suffix_len - 1)]
    return prompt + suffix               # in `hit`, the marker stops the match at exactly L


def expected_cached_tokens(mode, L):
    return L if mode == "hit" else 0


def zipf_choice(rng, n):
    # Same weighting as make_workloads.py: rank i is picked with weight 1/(i+1).
    return rng.choices(range(n), weights=[1 / (i + 1) for i in range(n)])[0]


# ----------------------------------------------------------------------------- server calls
BACKEND = "sglang"   # set from --backend; vllm is only for the PrefixBench-style reproduction


async def send(session, url, prompt, out_tokens):
    if BACKEND == "vllm":
        return await send_vllm(session, url, prompt, out_tokens)
    body = {
        "input_ids": prompt,
        "sampling_params": {
            "max_new_tokens": out_tokens,
            "temperature": 0,
            # Without this, a request could stop early at an end-of-sequence token and do
            # less decode work than the condition it is supposed to represent.
            "ignore_eos": True,
        },
    }
    async with session.post(f"{url}/generate", json=body) as resp:
        resp.raise_for_status()
        meta = (await resp.json())["meta_info"]
    if meta["completion_tokens"] != out_tokens:
        raise RuntimeError(f"asked for {out_tokens} output tokens, got {meta['completion_tokens']}")
    return meta["cached_tokens"]


async def send_vllm(session, url, prompt, out_tokens):
    # vLLM's OpenAI-style endpoint takes token IDs as the prompt too. The server has to run with
    # --served-model-name m and --enable-prompt-tokens-details, or the cached count is missing.
    body = {"model": "m", "prompt": prompt, "max_tokens": out_tokens, "temperature": 0, "ignore_eos": True}
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        resp.raise_for_status()
        usage = (await resp.json())["usage"]
    if usage["completion_tokens"] != out_tokens:
        raise RuntimeError(f"asked for {out_tokens} output tokens, got {usage['completion_tokens']}")
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


async def flush_cache(session, url):
    # Start every window from an empty cache so one window's leftovers can't turn into
    # the next window's hits. (vLLM only has this endpoint with VLLM_SERVER_DEV_MODE=1.)
    path = "/reset_prefix_cache" if BACKEND == "vllm" else "/flush_cache"
    async with session.post(f"{url}{path}") as resp:
        resp.raise_for_status()
    await asyncio.sleep(1)


# ----------------------------------------------------------------------------- one window
async def run_window(args, meter, mode, L, out_tokens, conc, rep, idle_w, think=0.0, n_prefixes=1,
                     source="random"):
    rng = random.Random(time.time_ns())
    # Prefix 0 is the one earlier runs used, so --prefixes 1 changes nothing.
    if source == "text":
        prefixes = [text_prefix(args.pool, L, args.seed + 7919 * k) for k in range(n_prefixes)]
    else:
        prefixes = [shared_prefix(L, args.seed + 7919 * k) for k in range(n_prefixes)]
    no_total_timeout = aiohttp.ClientTimeout(total=None, sock_read=900)  # long windows are normal
    tracer = Tracer(meter, args.trace) if args.trace else None
    log = []

    # aiohttp allows only 100 open connections by default, which would quietly cap conc at 100.
    # force_close in the gap experiments, as in replay: a connection left idle through a long
    # --think pause can pass the server's keep-alive timeout and be closed just as it's reused.
    # It's on for every window of those runs, so all their conditions connect the same way.
    connector = aiohttp.TCPConnector(limit=0, force_close=args.gap_columns)
    async with aiohttp.ClientSession(timeout=no_total_timeout, connector=connector) as session:
        await flush_cache(session, args.url)

        # Warm-up: one request kept out of the window, in every mode, so no condition starts
        # from cold GPU clocks. In `hit` it's also the request that builds the cache entry.
        # Its cost is logged separately, since what I care about is what a reused token costs.
        # With several prefixes each gets one, so every request in the window can be a hit.
        e, t = meter.millijoules(), time.time()
        for prefix in prefixes:
            await send(session, args.url, build_prompt(mode, prefix, args.suffix, rng, 0), out_tokens)
        warmup_active_j = round((meter.millijoules() - e) / 1000 - idle_w * (time.time() - t), 4)
        await asyncio.sleep(0.5)

        cached_counts = []
        issued = 0
        state_before = meter.gpu_state()
        e_start, t_start = meter.millijoules(), time.time()
        if tracer:
            tracer.start(t_start)

        async def client():
            # Closed loop: each client sends its next request as soon as the last one returns,
            # so exactly `conc` requests are in flight the whole time. The window only ends after
            # both enough requests and enough seconds. Short 1-token windows would otherwise be
            # done in a couple of seconds, which is too short to trust an energy delta.
            # With --think, the client pauses after every response instead, the last one
            # included, so each request in the window comes with exactly one gap.
            nonlocal issued
            while issued < args.min_requests or time.time() - t_start < args.min_seconds:
                issued += 1                  # request IDs start at 1; 0 belongs to the warm-up
                k = zipf_choice(rng, n_prefixes) if n_prefixes > 1 else 0
                prompt = build_prompt(mode, prefixes[k], args.suffix, rng, issued)
                sent = time.time()
                cached = await send(session, args.url, prompt, out_tokens)
                cached_counts.append(cached)
                log.append({"prompt": len(prompt), "cached": cached, "out": out_tokens, "prefix": k,
                            "t_send": round(sent - t_start, 4), "t_done": round(time.time() - t_start, 4)})
                if think:
                    await asyncio.sleep(think)

        await asyncio.gather(*(client() for _ in range(conc)))
        e_end, t_end = meter.millijoules(), time.time()
        trace = tracer.stop() if tracer else []
        state_after = meter.gpu_state()

    if issued > UNIQUE_HI - UNIQUE_LO:
        raise RuntimeError("window issued more requests than there are unique marker tokens")

    n = len(cached_counts)
    seconds = t_end - t_start
    total_j = (e_end - e_start) / 1000
    # Active energy = what the work added on top of a loaded-but-idle GPU. The idle part
    # depends only on how long the window ran, not on caching, so it's removed.
    active_j = total_j - idle_w * seconds
    expected = expected_cached_tokens(mode, L)

    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),          # tells sessions on different rented machines apart
        "gpu": meter.name,
        "tag": args.tag,
        "mode": mode, "L": L, "suffix": args.suffix, "out": out_tokens, "conc": conc, "rep": rep,
        "n_requests": n,
        # Any request whose cache count isn't what the condition promises makes the window invalid.
        "cache_mismatches": sum(c != expected for c in cached_counts),
        "min_cached": min(cached_counts), "max_cached": max(cached_counts),
        "seconds": round(seconds, 3),
        "total_j": round(total_j, 3),
        "idle_w": round(idle_w, 3),
        "active_j": round(active_j, 3),
        "active_j_per_req": round(active_j / n, 5),
        "total_j_per_req": round(total_j / n, 5),
        "warmup_active_j": warmup_active_j,
        "sm_mhz_start": state_before["sm_mhz"], "sm_mhz_end": state_after["sm_mhz"],
        "temp_start": state_before["temp_c"], "temp_end": state_after["temp_c"],
        "power_limit_w": state_before["power_limit_w"],
        "other_procs": state_after["other_procs"],
    }
    if args.gap_columns:
        row.update({"think": think, "prefixes": n_prefixes, "source": source, "window_id": f"{time.time_ns()}"})
    return row, log, trace


# ----------------------------------------------------------------------------- held-out replay
def load_workload(path):
    # One JSON line per request, made by make_workloads.py: {"window", "input_ids", "out"}.
    windows = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            windows.setdefault(r["window"], []).append(r)
    return windows


async def run_replay_window(args, meter, name, reqs, window, arrival, rate, idle_w):
    # Open loop: requests go out on a fixed schedule whether or not earlier ones are done,
    # like real traffic. Unlike the synthetic sweep, nothing here forces a hit or a miss.
    # Whatever the workload's structure makes reusable gets reused, and cached_tokens records it.
    rng = random.Random(f"{name}-{window}-{arrival}-{rate}")
    offsets, t = [], 0.0
    for _ in reqs:
        offsets.append(t)
        t += 1 / rate if arrival == "fixed" else rng.expovariate(rate)
    no_total_timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    tracer = Tracer(meter, args.trace) if args.trace else None
    log = []

    # force_close: with gaps between arrivals, a pooled connection can sit idle past the server's
    # keep-alive timeout and get closed just as it's reused (ServerDisconnectedError mid-run).
    async with aiohttp.ClientSession(timeout=no_total_timeout,
                                     connector=aiohttp.TCPConnector(limit=0, force_close=True)) as session:
        await flush_cache(session, args.url)

        # Same warm-up as the sweep, with random filler tokens. Workload prompts all start with
        # a chat-template token far above RAND_HI, so this can't become a cache hit for them.
        e, t = meter.millijoules(), time.time()
        warm = [UNIQUE_LO] + [rng.randint(RAND_LO, RAND_HI) for _ in range(args.suffix - 1)]
        await send(session, args.url, warm, 16)
        warmup_active_j = round((meter.millijoules() - e) / 1000 - idle_w * (time.time() - t), 4)
        await asyncio.sleep(0.5)

        state_before = meter.gpu_state()
        e_start, t_start = meter.millijoules(), time.time()
        if tracer:
            tracer.start(t_start)

        async def one(req, offset):
            await asyncio.sleep(max(0.0, t_start + offset - time.time()))
            sent = time.time()
            cached = await send(session, args.url, req["input_ids"], req["out"])
            log.append({"prompt": len(req["input_ids"]), "cached": cached, "out": req["out"],
                        "t_send": round(sent - t_start, 4), "t_done": round(time.time() - t_start, 4)})

        await asyncio.gather(*(one(r, o) for r, o in zip(reqs, offsets)))
        e_end, t_end = meter.millijoules(), time.time()
        trace = tracer.stop() if tracer else []
        state_after = meter.gpu_state()

    n = len(log)
    seconds = t_end - t_start
    total_j = (e_end - e_start) / 1000
    active_j = total_j - idle_w * seconds
    prompt = sum(r["prompt"] for r in log)
    cached = sum(r["cached"] for r in log)
    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "window_id": f"{time.time_ns()}",   # joins this row to its requests in the JSONL log
        "host": socket.gethostname(),
        "gpu": meter.name,
        "tag": args.tag,
        "workload": name, "window": window, "arrival": arrival, "rate": rate,
        "n_requests": n,
        "prompt_tokens": prompt, "cached_tokens": cached, "out_tokens": sum(r["out"] for r in log),
        "hit_rate": round(cached / prompt, 4),
        "seconds": round(seconds, 3),
        "total_j": round(total_j, 3),
        "idle_w": round(idle_w, 3),
        "active_j": round(active_j, 3),
        "active_j_per_req": round(active_j / n, 5),
        "total_j_per_req": round(total_j / n, 5),
        "warmup_active_j": warmup_active_j,
        "sm_mhz_start": state_before["sm_mhz"], "sm_mhz_end": state_after["sm_mhz"],
        "temp_start": state_before["temp_c"], "temp_end": state_after["temp_c"],
        "power_limit_w": state_before["power_limit_w"],
        "other_procs": state_after["other_procs"],
    }
    return row, log, trace


def save_row(path, row):
    # Written after every window, so a crash or a pod shutdown loses at most one window.
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def save_details(csv_path, window_id, log, trace):
    # Per-request timings and the power trace, both keyed by the window's row in the CSV.
    if log:
        with open(csv_path.removesuffix(".csv") + "_requests.jsonl", "a") as f:
            for req in log:
                f.write(json.dumps({"window_id": window_id, **req}) + "\n")
    if trace:
        path = csv_path.removesuffix(".csv") + "_trace.csv"
        is_new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["window_id", *trace[0]])
            if is_new:
                writer.writeheader()
            writer.writerows({"window_id": window_id, **point} for point in trace)


def print_row(i, total, row):
    warn = "   <-- cache mismatch, don't use this window" if row["cache_mismatches"] else ""
    gaps = f"think={row['think']:g} p={row['prefixes']:<3}{row['source'][:4]} " if "think" in row else ""
    print(f"[{i}/{total}] {row['mode']:>4} L={row['L']:<5} out={row['out']:<4} c={row['conc']:<3} {gaps}"
          f"rep={row['rep']}  n={row['n_requests']:<5} {row['seconds']:>6.1f}s  "
          f"{row['active_j_per_req']:.4f} J/req  cached {row['min_cached']}..{row['max_cached']}{warn}",
          flush=True)


def measure_idle(meter, seconds):
    # Run this with the server up and the model loaded but no requests. That's the baseline
    # I subtract. An empty GPU with no model loaded would read lower and give the wrong number.
    # The power reading is sampled alongside as a cross-check: if the counter is honest,
    # its average over the same stretch should come out about the same.
    e, t = meter.millijoules(), time.time()
    samples = []
    while time.time() - t < seconds:
        samples.append(meter.watts())
        time.sleep(0.5)
    idle_w = (meter.millijoules() - e) / 1000 / (time.time() - t)
    if samples[0] is not None:
        print(f"idle check: counter {idle_w:.2f} W vs power reading {sum(samples) / len(samples):.2f} W")
    return idle_w


# ----------------------------------------------------------------------------- check
async def check(args, modes, L):
    rng = random.Random(1)
    prefix = shared_prefix(L, args.seed)
    async with aiohttp.ClientSession() as session:
        for mode in modes:
            await flush_cache(session, args.url)
            if mode == "hit":
                first = await send(session, args.url, build_prompt(mode, prefix, args.suffix, rng, 0), 1)
                print(f" hit warm-up: cached_tokens = {first} (should be 0)")
            got = [await send(session, args.url, build_prompt(mode, prefix, args.suffix, rng, k), 1)
                   for k in range(1, 6)]
            want = expected_cached_tokens(mode, L)
            verdict = "PASS" if all(g == want for g in got) else "FAIL"
            print(f"{mode:>4} L={L}: cached_tokens = {got}, expected {want} -> {verdict}")


# ----------------------------------------------------------------------------- main
def int_list(text):
    return [int(x) for x in text.split(",")]


def float_list(text):
    return [float(x) for x in text.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "idle", "sweep", "replay"])
    p.add_argument("--url", default="http://localhost:30000")
    p.add_argument("--energy", choices=["nvml", "mock"], default="nvml")
    p.add_argument("--backend", choices=["sglang", "vllm"], default="sglang")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--csv", default="results.csv")
    p.add_argument("--tag", default="", help="label for the rows, e.g. reference, pilot, main")
    p.add_argument("--seed", type=int, default=0, help="fixes the prefixes and the run order")
    p.add_argument("--modes", default="miss,hit", help="miss,hit on a cache-on server; off on a cache-off server")
    p.add_argument("--L", default="0,512,1024,2048,4096,8192", help="prefix lengths")
    p.add_argument("--out", default="1", help="output lengths")
    p.add_argument("--conc", default="1", help="requests in flight")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--suffix", type=int, default=64, help="unique tokens after the prefix")
    p.add_argument("--min-requests", type=int, default=40)
    p.add_argument("--min-seconds", type=float, default=30)
    p.add_argument("--idle-seconds", type=float, default=60)
    p.add_argument("--idle-watts", type=float, help="reuse an idle value measured earlier this session")
    p.add_argument("--workloads", default="", help="replay: comma-separated JSONL files from make_workloads.py")
    p.add_argument("--arrival", default="fixed,poisson", help="replay: fixed and/or poisson")
    p.add_argument("--rate", default="1,4", help="replay: requests per second")
    p.add_argument("--think", default="0", help="sweep: seconds each client pauses after a response")
    p.add_argument("--prefixes", default="1", help="sweep: number of distinct shared prefixes")
    p.add_argument("--trace", type=float, default=0, help="sample power every this many seconds (0 = off)")
    p.add_argument("--source", default="random", help="sweep: random and/or text prefixes")
    p.add_argument("--text-file", help="sweep: workload JSONL whose prompts supply --source text prefixes")
    args = p.parse_args()
    sources = args.source.split(",")
    if "text" in sources:
        if not args.text_file:
            p.error("--source text needs --text-file")
        args.pool = text_pool(args.text_file)
    # Extra columns only when a gap option is used, so appending to an older CSV still works.
    args.gap_columns = (float_list(args.think) != [0] or int_list(args.prefixes) != [1] or args.trace > 0
                        or sources != ["random"])

    global BACKEND
    BACKEND = args.backend
    meter = MockEnergy(args.url) if args.energy == "mock" else NvmlEnergy(args.gpu)
    modes = args.modes.split(",")

    if args.cmd == "check":
        asyncio.run(check(args, modes, max(int_list(args.L))))
        return

    idle_w = args.idle_watts
    if idle_w is None:
        print(f"measuring idle power for {args.idle_seconds:.0f}s, don't send requests...", flush=True)
        idle_w = measure_idle(meter, args.idle_seconds)
    print(f"idle: {idle_w:.2f} W on {meter.name}", flush=True)
    if args.cmd == "idle":
        return

    if args.cmd == "replay":
        # Every window is replayed under every arrival pattern and rate, so the comparisons
        # between them are matched: same requests, only the timing differs.
        workloads = {os.path.basename(path).removesuffix(".jsonl"): load_workload(path)
                     for path in args.workloads.split(",")}
        runs = [(name, w, a, r) for name, wins in workloads.items() for w in sorted(wins)
                for a in args.arrival.split(",") for r in map(float, args.rate.split(","))]
        random.Random(args.seed).shuffle(runs)
        if os.path.exists(args.csv):
            # Resuming an interrupted replay: skip the windows the CSV already has.
            with open(args.csv) as f:
                done = {(r["workload"], int(r["window"]), r["arrival"], float(r["rate"]))
                        for r in csv.DictReader(f)}
            runs = [run for run in runs if run not in done]
        req_log = args.csv.removesuffix(".csv") + "_requests.jsonl"
        print(f"{len(runs)} replay windows -> {args.csv}, requests -> {req_log}", flush=True)
        for i, (name, w, a, r) in enumerate(runs, 1):
            row, log, trace = asyncio.run(run_replay_window(args, meter, name, workloads[name][w], w, a, r, idle_w))
            save_row(args.csv, row)
            save_details(args.csv, row["window_id"], log, trace)
            print(f"[{i}/{len(runs)}] {name:>8} w={w} {a:>7} {r:g}/s  n={row['n_requests']}  "
                  f"{row['seconds']:>6.1f}s  hit {100 * row['hit_rate']:.0f}%  "
                  f"{row['active_j_per_req']:.3f} J/req", flush=True)
        return

    windows = [(m, L, o, c, th, n, s, r)
               for m in modes for L in int_list(args.L) for o in int_list(args.out)
               for c in int_list(args.conc) for th in float_list(args.think)
               for n in int_list(args.prefixes) for s in sources for r in range(args.repeats)
               if not (m == "hit" and L == 0)        # with no prefix, hit and miss are the same run
               and not (n > 1 and L == 0)            # and there's nothing to have several of
               and not (s == "text" and L == 0)]     # or to take from text
    # Shuffled so slow drift (the GPU warming up over an hour, say) spreads across all
    # conditions instead of landing on whichever one happened to run last.
    random.Random(args.seed).shuffle(windows)
    print(f"{len(windows)} windows -> {args.csv}", flush=True)

    for i, (mode, L, out_tokens, conc, think, n_prefixes, source, rep) in enumerate(windows, 1):
        row, log, trace = asyncio.run(run_window(args, meter, mode, L, out_tokens, conc, rep, idle_w,
                                                 think, n_prefixes, source))
        save_row(args.csv, row)
        if args.gap_columns:
            save_details(args.csv, row["window_id"], log, trace)
        print_row(i, len(windows), row)


if __name__ == "__main__":
    main()