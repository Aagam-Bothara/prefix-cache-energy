"""
Every figure and diagram for the final report and the talk, written to report/figures/ as
.pdf (IEEE column 3.5 in or full width 7.16 in) and .png (200 dpi, for slides).

All numbers come from the CSVs under results/ through the project's own analysis code
(analyze.py, fit_accounting.py, analyze_gaps.py), so they match the report tables. The only
hand-typed results are the fitted gap-term constants below, and each run re-fits them from the
pause sweeps and prints both so a drift is visible.

Each figure is one function. Data that has not arrived yet (second A100 rate replays, real-text
vs random prompts, H100/A40 pause sweeps) is found by globbing results/; a figure whose data is
missing prints a note and is skipped.

  python make_figures.py              # everything
  python make_figures.py --only a,d   # just some figures (letters) or diagrams (conditions, ...)
"""
import argparse
import bisect
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import analyze                      # noqa: E402  load, discount, discount_ci, saved, saved_ci, t_interval
import analyze_gaps as ag           # noqa: E402  load_windows, busy_spans, hold_fit
import fit_accounting as fa         # noqa: E402  load, load_heldout, fit, predict, VARIANTS, MODELS, gap_energy

mean = statistics.fmean
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "figures")
COL, FULL = 3.5, 7.16               # IEEE column and full text width, inches

# ------------------------------------------------------------------ data sources
def R(*p):
    return os.path.join(RES, *p)

Q25_TRAIN = [R("a100_2026-10-27", "results.csv"), R("a100_2026-10-27", "results_grid.csv"),
             R("a100_2026-10-27_cell4", "results_grid_cell4.csv"), R("a100_2026-10-29_heldout", "results_gaps.csv")]
Q3_TRAIN = [R("a100_2026-10-27_qwen3", "results_qwen3.csv"), R("a100_2026-10-29_qwen3_gaps", "results_qwen3_gaps.csv")]
GAPS = R("a100_2026-11-10_gaps")

MODELS = {   # key -> everything that differs between the two models
    "qwen2.5": dict(label="Qwen2.5-7B", fa_key="qwen2.5-7b", color="#c25e0b", train=Q25_TRAIN,
                    heldout=R("a100_2026-10-29_heldout_resume", "results_heldout.csv"),
                    gap_w=29.8, gap_s=1.36,   # fitted constants (analyze_gaps.py hold fit)
                    sweep=os.path.join(GAPS, "results_gapstest.csv"),
                    replay=os.path.join(GAPS, "results_gapstest_replay.csv")),
    "qwen3": dict(label="Qwen3-8B", fa_key="qwen3-8b", color="#2b6c8c", train=Q3_TRAIN,
                  heldout=R("a100_2026-10-29_heldout_resume", "results_heldout_qwen3.csv"),
                  gap_w=29.3, gap_s=1.35,
                  sweep=os.path.join(GAPS, "results_gapstest_qwen3.csv"),
                  replay=os.path.join(GAPS, "results_gapstest_qwen3_replay.csv")),
}
RQ1_FILES = Q25_TRAIN               # the D(L) grid is the Qwen2.5 training data, tag main

# ------------------------------------------------------------------ style
GREY = "#8a8a8a"
INK, MUTED = "#222222", "#666666"
CONC_COLORS = {1: "#e9a35f", 4: "#c25e0b", 16: "#6e3304"}   # sequential orange, light -> dark
CONC_MARKERS = {1: "o", 4: "s", 16: "^"}
GPU_COLORS = {"A100": "#c25e0b", "H100": "#7b4f9d", "A40": "#3d7f4a"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titleweight": "normal",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
    "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "text.color": INK, "axes.labelcolor": INK, "legend.frameon": False, "lines.linewidth": 1.5,
    "lines.markersize": 4, "errorbar.capsize": 0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 200, "mathtext.default": "regular",
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  -> report/figures/{name}.pdf / .png")


def missing(*paths):
    gone = [p for p in paths if not os.path.exists(p)]
    for p in gone:
        print(f"  note: {os.path.relpath(p, ROOT)} not found yet, skipping")
    return bool(gone)


def ci_mean(x):
    # 95% t-interval of a mean over windows, the same machinery analyze.py uses.
    return analyze.t_interval(mean(x), [x], [1]) if len(x) > 1 else (mean(x), mean(x))


def use_model(key):
    # fit_accounting's FLOP variant reads module-level model shapes.
    fa.PARAMS, fa.LAYERS, fa.HIDDEN = fa.MODELS[MODELS[key]["fa_key"]]


def model_of(path):
    return "qwen3" if "qwen3" in os.path.basename(path).lower() else "qwen2.5"


def gpu_of(path):
    d = os.path.basename(os.path.dirname(path)).lower()
    return next((g for g in ("h100", "a100", "a40") if d.startswith(g)), d.split("_")[0]).upper()


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_requests(csv_path, ids=None):
    reqs = defaultdict(list)
    with open(csv_path.removesuffix(".csv") + "_requests.jsonl") as f:
        for line in f:
            q = json.loads(line)
            if ids is None or q["window_id"] in ids:
                reqs[q["window_id"]].append(q)
    return reqs


def read_trace(csv_path, ids):
    trace = defaultdict(list)
    with open(csv_path.removesuffix(".csv") + "_trace.csv", newline="") as f:
        for p in csv.DictReader(f):
            if p["window_id"] in ids:
                trace[p["window_id"]].append(p)
    for v in trace.values():
        v.sort(key=lambda p: float(p["t"]))
    return trace


# ------------------------------------------------------------------ shared computations
_heldout_cache = {}


def heldout_errors(key):
    """Signed relative error per held-out window, per variant, without and with the gap term.
    Mirrors fit_accounting.heldout_report (which only prints) using its own fit/predict."""
    if key in _heldout_cache:
        return _heldout_cache[key]
    m = MODELS[key]
    use_model(key)
    train = fa.load(m["train"], "main")
    concs = sorted({w["conc"] for w in train})          # --load-term
    windows = fa.load_heldout(m["heldout"])
    gaps = [fa.gap_energy(w, m["gap_w"], m["gap_s"]) for w in windows]
    out = {"windows": windows, "n_train": len(train), "nogap": {}, "gap": {}}
    for v in fa.VARIANTS:
        coef = fa.fit(v, train, concs)
        for name, g in (("nogap", [0.0] * len(windows)), ("gap", gaps)):
            out[name][v] = [(fa.predict(v, coef, w["requests"], concs).sum() + gi - float(w["row"]["active_j"]))
                            / float(w["row"]["active_j"]) for w, gi in zip(windows, g)]
    coef = fa.fit("explicit", train, concs)
    out["a"], out["b"] = coef[0], coef[1]
    _heldout_cache[key] = out
    return out


def sweep_cells(path, tags):
    # (L, out, think) -> active J/request per window, prefixes = 1 only
    cells = defaultdict(list)
    for r in ag.load_windows(path, set(tags)):
        if int(r["prefixes"]) == 1:
            cells[(int(r["L"]), int(r["out"]), float(r["think"]))].append(float(r["active_j_per_req"]))
    return cells


def gap_points(path):
    """Per shape: think -> (mean gap cost, CI) and the per-window points hold_fit uses,
    following analyze_gaps.fit_hold exactly (window J/request minus the shape's think=0 mean)."""
    # Keys and their insertion order copy analyze_gaps.gap_report, so the bootstrap in
    # hold_fit_ci resamples the same point list and reproduces its CIs exactly.
    cells = defaultdict(list)
    for r in ag.load_windows(path, {"decay-rag", "decay-agent"}):
        key = (r["mode"], int(r["L"]), int(r["out"]), int(r["conc"]), int(r["prefixes"]), float(r["think"]))
        cells[key].append(float(r["active_j_per_req"]))
    shapes, points = {}, []
    for key, v in cells.items():
        base = cells.get((*key[:5], 0.0))
        if key[5] > 0 and base:
            points += [(key[5], e - mean(base)) for e in v]
    for key in sorted(cells):
        base = cells.get((*key[:5], 0.0))
        if key[5] > 0 and base:
            lo, hi = analyze.saved_ci(cells[key], base)
            shapes.setdefault((key[1], key[2]), []).append((key[5], analyze.saved(cells[key], base), lo, hi))
    return shapes, points


def hold_fit_ci(points, n_boot=300):
    P, T = ag.hold_fit(points)
    rng = np.random.default_rng(0)
    boot = [ag.hold_fit([points[i] for i in rng.integers(len(points), size=len(points))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    return P, T, (lo[0], hi[0]), (lo[1], hi[1])


SHAPE_NAME = {(5440, 21): "RAG-shaped", (3040, 73): "agent-shaped"}
SHAPE_MARKER = {(5440, 21): "o", (3040, 73): "s"}


# ================================================================== figures
def fig_a_discount():
    """D(L) vs prefix length, one panel per output length, one line per concurrency."""
    print("\n[a] D(L) by output length and concurrency (Qwen2.5-7B, A100)")
    if missing(*RQ1_FILES):
        return
    cells = {}
    for p in RQ1_FILES:
        c, _ = analyze.load(p, "main")
        for k, v in c.items():
            if k in cells:
                print(f"  warning: cell {k} appears in two files; keeping the first")
                continue
            cells[k] = v
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.35), sharey=True, layout="constrained")
    for ax, out in zip(axes, (1, 128, 512)):
        ax.axhline(0.9, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
        for i, conc in enumerate((1, 4, 16)):
            miss0 = cells.get(("miss", 0, out, conc))
            Ls = sorted(L for (m, L, o, c) in cells if m == "hit" and o == out and c == conc and L > 0)
            if not miss0 or not Ls:
                continue
            D = [analyze.discount(cells[("miss", L, out, conc)], cells[("hit", L, out, conc)], miss0) for L in Ls]
            CI = [analyze.discount_ci(cells[("miss", L, out, conc)], cells[("hit", L, out, conc)], miss0) for L in Ls]
            if out == 512 and conc == 1:
                half = max((hi - lo) / 2 for lo, hi in CI)
                print(f"  out=512 c=1: NOT RESOLVED, D {min(D):.2f}..{max(D):.2f}, CI half-widths up to {half:.2f}; not plotted")
                ax.text(0.97, 0.04, f"c = 1 not resolved (10-request\nwindows, 95% CI up to ±{half:.1f})",
                        transform=ax.transAxes, fontsize=6.5, color=MUTED, va="bottom", ha="right")
                continue
            x = np.array(Ls) * (1.10 ** (i - 1))                  # small dodge on the log axis
            lo = np.array([d - c[0] for d, c in zip(D, CI)])
            hi = np.array([c[1] - d for d, c in zip(D, CI)])
            ax.errorbar(x, D, yerr=[lo, hi], color=CONC_COLORS[conc], marker=CONC_MARKERS[conc],
                        lw=1.3, elinewidth=0.8, ms=3.8, label=f"c = {conc}", zorder=3)
            print(f"  out={out:<3} c={conc:<2} " + "  ".join(f"L={L}: {d:.3f} [{c[0]:.3f},{c[1]:.3f}]"
                                                         for L, d, c in zip(Ls, D, CI)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 1024, 2048, 4096, 8192], ["512", "1k", "2k", "4k", "8k"])
        ax.minorticks_off()
        ax.set_title(f"{out} output token{'s' if out > 1 else ''}")
        ax.set_xlabel("Shared prefix length L (tokens)")
    axes[0].set_ylabel("Discount D(L)")
    axes[0].set_ylim(0.42, 1.16)
    axes[0].text(480, 0.885, "pricing rule b = 0.1a gives D ≈ 0.9", fontsize=6.5, color=MUTED, va="top")
    axes[1].legend(loc="lower right", handlelength=1.8, ncol=3, columnspacing=1.0)
    save(fig, "fig_a_discount")


def fig_b_heldout_variants():
    """Held-out MAE by accounting variant, without vs with the gap term, both models."""
    print("\n[b] held-out MAE by variant, without / with gap term")
    if missing(*[m["heldout"] for m in MODELS.values()], *Q25_TRAIN, *Q3_TRAIN):
        return
    names = {"unaware": "cache-\nunaware", "pricing": "pricing", "flops": "FLOP-\ninformed", "explicit": "explicit"}
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.3), sharey=True, layout="constrained")
    x = np.arange(len(fa.VARIANTS))
    w = 0.4
    for ax, key in zip(axes, MODELS):
        m, e = MODELS[key], heldout_errors(key)
        no = [100 * np.mean(np.abs(e["nogap"][v])) for v in fa.VARIANTS]
        yes = [100 * np.mean(np.abs(e["gap"][v])) for v in fa.VARIANTS]
        ax.bar(x - w / 2 - 0.01, no, w, color=GREY, label="without gap term")
        ax.bar(x + w / 2 + 0.01, yes, w, color=m["color"], label="with gap term")
        for xi, a, b in zip(x, no, yes):
            ax.text(xi - w / 2 - 0.01, a + 0.6, f"{a:.1f}", ha="center", va="bottom", fontsize=5, color=INK)
            ax.text(xi + w / 2 + 0.01, b + 0.6, f"{b:.1f}", ha="center", va="bottom", fontsize=5, color=INK)
        ax.set_xticks(x, [names[v] for v in fa.VARIANTS], fontsize=6, rotation=0)
        ax.set_title(m["label"])
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", handlelength=1.0, fontsize=6)
        print(f"  {m['label']}: " + ", ".join(f"{v} {a:.1f}% -> {b:.1f}%" for v, a, b in zip(fa.VARIANTS, no, yes)))
        rng = np.random.default_rng(0)
        blocks = [(w_["row"]["workload"], w_["row"]["window"]) for w_ in e["windows"]]
        for g in ("nogap", "gap"):
            d = [abs(a) - abs(b) for a, b in zip(e[g]["explicit"], e[g]["unaware"])]
            dp = [abs(a) - abs(b) for a, b in zip(e[g]["explicit"], e[g]["pricing"])]
            print(f"    {g:<5} explicit-unaware {100 * np.mean(d):+.1f} pts p={fa.paired_test(d, blocks, rng):.4f}; "
                  f"explicit-pricing {100 * np.mean(dp):+.1f} pts p={fa.paired_test(dp, blocks, rng):.4f}")
    axes[0].set_ylabel("Held-out mean abs. error (%)")
    axes[0].set_ylim(0, 52)
    save(fig, "fig_b_heldout_variants")


GROUP_ORDER = [("rag", 1.0), ("rag", 4.0), ("agent", 1.0), ("agent", 4.0), ("sharegpt", 1.0), ("sharegpt", 4.0)]
GROUP_LABEL = {"rag": "RAG", "agent": "Agent", "sharegpt": "ShareGPT"}


def fig_c_heldout_groups():
    """Signed held-out error of the explicit model by workload and rate, without vs with gap term."""
    print("\n[c] explicit model: held-out error by workload x rate (fixed + Poisson pooled)")
    if missing(*[m["heldout"] for m in MODELS.values()]):
        return
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True, layout="constrained")
    x = np.arange(len(GROUP_ORDER))
    w = 0.38
    rng = np.random.default_rng(1)
    for ax, key in zip(axes, MODELS):
        m, e = MODELS[key], heldout_errors(key)
        ax.axhline(0, color="#999999", lw=0.6)
        for j, (name, color, dx) in enumerate((("nogap", GREY, -w / 2 - 0.01), ("gap", m["color"], w / 2 + 0.01))):
            means = []
            for xi, (wl, rate) in zip(x, GROUP_ORDER):
                errs = [100 * er for er, win in zip(e[name]["explicit"], e["windows"])
                        if win["row"]["workload"] == wl and float(win["row"]["rate"]) == rate]
                means.append(np.mean(errs))
                ax.scatter(xi + dx + rng.uniform(-0.09, 0.09, len(errs)), errs, s=6, color="white",
                           edgecolor=INK, linewidth=0.5, zorder=4)
            ax.bar(x + dx, means, w, color=color, label="without gap term" if name == "nogap" else "with gap term",
                   zorder=2)
            print(f"  {m['label']} {name:<5} mean signed error: " +
                  ", ".join(f"{GROUP_LABEL[wl]} {r:g}/s {mu:+.1f}%" for (wl, r), mu in zip(GROUP_ORDER, means)))
        mae = {g: 100 * np.mean(np.abs(e[g]["explicit"])) for g in ("nogap", "gap")}
        ax.set_title(f"{m['label']}, explicit model (all windows: MAE {mae['nogap']:.1f}% → {mae['gap']:.1f}%)")
        ax.set_xticks(x, [f"{GROUP_LABEL[wl]}\n{r:g} req/s" for wl, r in GROUP_ORDER])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Prediction error (%)\nbelow 0 = underpredicts")
    handles = [Rectangle((0, 0), 1, 1, color=GREY), Rectangle((0, 0), 1, 1, color=MODELS["qwen2.5"]["color"]),
               Rectangle((0, 0), 1, 1, color=MODELS["qwen3"]["color"]),
               Line2D([], [], ls="", marker="o", mfc="white", mec=INK, mew=0.5, ms=3)]
    axes[1].legend(handles, ["without gap term", "with gap term (Qwen2.5)", "with gap term (Qwen3)", "one window"],
                   loc="lower right", ncol=2, handlelength=1.0, columnspacing=1.0)
    save(fig, "fig_c_heldout_groups")


def decay_profile(path, tag="decay-rag", think=5.0, bin_w=0.05, tmax=3.5):
    """Power above idle while no request is in flight, binned by time since the GPU went quiet.
    Same interval logic as analyze_gaps.decay_report, on finer bins, with the instant reading."""
    rows = [r for r in ag.load_windows(path, {tag}) if float(r["think"]) == think]
    ids = {r["window_id"] for r in rows}
    reqs, trace = read_requests(path, ids), read_trace(path, ids)
    nb = int(round(tmax / bin_w))
    sec, inst, cnt, mhz = (np.zeros(nb) for _ in range(4))
    for r in rows:
        idle = float(r["idle_w"])
        starts, ends = ag.busy_spans(reqs[r["window_id"]])
        pts = trace[r["window_id"]]
        for p0, p1 in zip(pts, pts[1:]):
            a, b = float(p0["t"]), float(p1["t"])
            dt = b - a
            i = bisect.bisect_right(starts, b) - 1
            if dt <= 0 or i < 0 or ends[i] > a:
                continue
            k = int((a - ends[i]) / bin_w)
            if k >= nb:
                continue
            sec[k] += dt
            inst[k] += (float(p1["power_instant_w"]) - idle) * dt
            cnt[k] += (float(p1["mj"]) - float(p0["mj"])) / 1000 - idle * dt
            mhz[k] += float(p1["sm_mhz"]) * dt
    ok = sec > 0
    t = (np.arange(nb) + 0.5) * bin_w
    return dict(t=t[ok], inst=inst[ok] / sec[ok], counter=cnt[ok] / sec[ok], mhz=mhz[ok] / sec[ok],
                windows=len(rows), idle=mean(float(r["idle_w"]) for r in rows))


def fig_d_decay():
    """Power above idle vs time since quiet (decay-rag, 5 s pauses), with the fitted hold."""
    print("\n[d] power decay after a request (decay-rag, think = 5 s windows)")
    if missing(*[m["sweep"] for m in MODELS.values()]):
        return
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(COL, 2.6), sharex=True, layout="constrained",
                                  gridspec_kw={"height_ratios": [2.3, 1]})
    ymax = 125
    for j, key in enumerate(MODELS):
        m = MODELS[key]
        d = decay_profile(m["sweep"])
        P, T = ag.hold_fit(gap_points(m["sweep"])[1])
        ax.plot(d["t"], d["inst"], color=m["color"], lw=1.3, label=m["label"], zorder=3, drawstyle="steps-mid")
        ax.plot([0, T, T], [P, P, 0], color=m["color"], lw=0.9, ls=(0, (3, 2)), zorder=2)
        ax2.plot(d["t"], d["mhz"], color=m["color"], lw=1.1, drawstyle="steps-mid")
        peak = d["inst"][0]
        plateau = d["inst"][(d["t"] > 0.3) & (d["t"] < 1.3)].mean()
        after = d["inst"][d["t"] > 2.2].mean()
        mhz_hold = d["mhz"][(d["t"] > 0.3) & (d["t"] < 1.3)].mean()
        mhz_after = d["mhz"][d["t"] > 2.2].mean()
        print(f"  {m['label']}: {d['windows']} windows, idle {d['idle']:.1f} W; instant power above idle "
              f"{peak:.0f} W in first 50 ms, {plateau:.1f} W at 0.3-1.3 s, {after:.1f} W after 2.2 s; "
              f"SM {mhz_hold:.0f} -> {mhz_after:.0f} MHz; hold fit P={P:.1f} W T={T:.2f} s")
        print(f"    counter-derived above idle: {d['counter'][0]:.0f} W first 50 ms, "
              f"{d['counter'][(d['t'] > 0.3) & (d['t'] < 1.3)].mean():.1f} W at 0.3-1.3 s (100 ms counter smears the first 0.2 s)")
        # where the trace itself says the hold ends, and what it holds, vs the energy-fitted T and P*T
        drop = d["t"][(d["t"] > 0.3) & (d["inst"] < P / 2)]
        bw = d["t"][1] - d["t"][0]
        held = d["counter"][d["t"] > 0.2].sum() * bw
        print(f"    trace: power falls below {P / 2:.0f} W above idle at {drop[0]:.2f} s (fit T {T:.2f} s); "
              f"energy above idle from 0.2 s on {held:.1f} J per quiet stretch (fit P*T {P * T:.1f} J)")
        ax.text(T + 0.06, P + 20 - 13 * j, f"{m['label']} fit: {P:.1f} W for {T:.2f} s", color=INK, fontsize=6.5)
        if j == 0:
            ax.text(0.17, ymax - 4, f"↑ peak {peak:.0f} W in the first 50 ms", fontsize=6.3, color=MUTED, va="top")
    ax.set_ylim(-8, ymax)
    ax.set_ylabel("Power above idle (W)")
    ax.legend(loc="upper right", handlelength=1.5, bbox_to_anchor=(1.0, 0.86))
    ax.text(2.15, 16, "dashed: hold P·min(g, T) fitted\nto the pause sweeps' energy", ha="left", va="center",
            fontsize=6.3, color=MUTED)
    ax2.set_ylabel("SM clock (MHz)")
    ax2.set_ylim(1100, 1450)
    ax2.set_xlabel("Time since the last request finished (s)")
    ax2.set_xlim(0, 3.5)
    save(fig, "fig_d_decay")


def fig_e_gap_cost():
    """Gap cost per request vs pause length, with the fitted P*min(g, T) curve, both models."""
    print("\n[e] gap cost per request vs pause length (A100)")
    if missing(*[m["sweep"] for m in MODELS.values()]):
        return
    fig, ax = plt.subplots(figsize=(COL, 2.45), layout="constrained")
    g = np.linspace(0, 5.2, 400)
    for j, key in enumerate(MODELS):
        m = MODELS[key]
        shapes, points = gap_points(m["sweep"])
        P, T, (plo, phi), (tlo, thi) = hold_fit_ci(points)
        ax.plot(g, P * np.minimum(g, T), color=m["color"], lw=1.0, zorder=2)
        print(f"  {m['label']}: hold fit over {len(points)} windows P={P:.1f} W [{plo:.1f}, {phi:.1f}], "
              f"T={T:.2f} s [{tlo:.2f}, {thi:.2f}], max {P * T:.1f} J/gap "
              f"(constants used elsewhere: {m['gap_w']} W, {m['gap_s']} s)")
        for shape, pts in shapes.items():
            th, c, lo, hi = map(np.array, zip(*pts))
            dx = (-0.04 if j == 0 else 0.04)
            ax.errorbar(th + dx, c, yerr=[c - lo, hi - c], ls="", marker=SHAPE_MARKER[shape], color=m["color"],
                        mfc=m["color"] if shape == (5440, 21) else "white", mew=0.9, ms=4, elinewidth=0.8, zorder=3)
            print(f"    {SHAPE_NAME[shape]}: " + ", ".join(f"{t:g}s {v:+.1f} J [{a:+.1f},{b:+.1f}]"
                                                         for t, v, a, b in zip(th, c, lo, hi)))
    handles = [Line2D([], [], color=MODELS[k]["color"], lw=1.0) for k in MODELS] + \
              [Line2D([], [], ls="", marker="o", color=INK, ms=4),
               Line2D([], [], ls="", marker="s", color=INK, mfc="white", ms=4)]
    ax.legend(handles, [f"{MODELS[k]['label']}: fit P·min(g, T)" for k in MODELS] +
              ["RAG-shaped (L 5440, out 21)", "agent-shaped (L 3040, out 73)"], loc="lower right")
    ax.set_xlabel("Pause after each response, g (s)")
    ax.set_ylabel("Extra energy per request (J)")
    ax.set_xlim(-0.1, 5.3)
    ax.set_ylim(0, 55)
    save(fig, "fig_e_gap_cost")


def fig_f_2x2():
    """1 vs 20 cached prefixes x no pause vs 0.7 s, both models: cell means and effects."""
    print("\n[f] 2x2: prefixes x pause (RAG-shaped, L 5440, out 21)")
    if missing(*[m["sweep"] for m in MODELS.values()]):
        return
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(COL, 2.85), layout="constrained",
                                  gridspec_kw={"height_ratios": [1.35, 1]})
    order = [(1, 0.0), (20, 0.0), (1, 0.7), (20, 0.7)]
    x = np.arange(4)
    w = 0.38
    effects_y = np.arange(3)[::-1]
    for j, key in enumerate(MODELS):
        m = MODELS[key]
        cells = defaultdict(list)
        for r in ag.load_windows(m["sweep"], {"2x2"}):
            cells[(int(r["prefixes"]), float(r["think"]))].append(float(r["active_j_per_req"]))
        if len(cells) != 4:
            print(f"  {m['label']}: 2x2 cells missing")
            continue
        mu = [mean(cells[k]) for k in order]
        ci = [ci_mean(cells[k]) for k in order]
        dx = -w / 2 - 0.01 if j == 0 else w / 2 + 0.01
        ax.bar(x + dx, mu, w, color=m["color"], label=m["label"], zorder=2)
        ax.errorbar(x + dx, mu, yerr=[[a - c[0] for a, c in zip(mu, ci)], [c[1] - a for a, c in zip(mu, ci)]],
                    ls="", color=INK, elinewidth=0.8, zorder=3)
        a, b, c, d = (cells[k] for k in order)
        inter = mean(d) - mean(b) - mean(c) + mean(a)
        inter_ci = analyze.t_interval(inter, [d, b, c, a], [1, -1, -1, 1])
        effs = [(analyze.saved(b, a), analyze.saved_ci(b, a)), (analyze.saved(c, a), analyze.saved_ci(c, a)),
                (inter, inter_ci)]
        yy = effects_y + (0.13 if j == 0 else -0.13)
        for k, (y, (v, (lo, hi))) in enumerate(zip(yy, effs)):
            ax2.errorbar(v, y, xerr=[[v - lo], [hi - v]], marker="o", color=m["color"], ms=3.5, elinewidth=1.0)
            if k < 2:
                ax2.text(hi + 0.5, y, f"{v:+.2f} J" if abs(v) < 1 else f"{v:+.1f} J", va="center", fontsize=6,
                         color=INK)
        print(f"  {m['label']}: cells " + ", ".join(f"p{k[0]}/t{k[1]:g} {v:.2f} J" for k, v in zip(order, mu)))
        print(f"    20 vs 1 prefixes (no pause) {effs[0][0]:+.2f} J [{effs[0][1][0]:+.2f}, {effs[0][1][1]:+.2f}]; "
              f"0.7 s pause (1 prefix) {effs[1][0]:+.2f} J [{effs[1][1][0]:+.2f}, {effs[1][1][1]:+.2f}] "
              f"({100 * effs[1][0] / mean(a):+.1f}%); interaction {inter:+.2f} J [{inter_ci[0]:+.2f}, {inter_ci[1]:+.2f}]")
    ax.set_xticks(x, ["1 prefix\nno pause", "20 prefixes\nno pause", "1 prefix\n0.7 s pause", "20 prefixes\n0.7 s pause"])
    ax.set_ylabel("Energy per request (J)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    ax2.set_xlim(-4, 27.5)
    ax2.axvline(0, color="#999999", lw=0.6)
    ax2.set_yticks(effects_y, ["20 vs 1 prefixes\n(no pause)", "0.7 s pause\n(1 prefix)", "interaction"])
    ax2.set_xlabel("Effect on energy per request (J, 95% CI)")
    ax2.set_ylim(-0.6, 2.6)
    ax2.grid(axis="y", visible=False)
    save(fig, "fig_f_2x2")


def fig_g_trace(t0=30.0, span=10.0, workload="rag", window="0"):
    """A 10 s excerpt of the traced RAG replay at 1 req/s (Qwen2.5): instant power, busy spans."""
    print(f"\n[g] raw trace excerpt, {workload} replay window {window}, t = {t0:g}-{t0 + span:g} s")
    m = MODELS["qwen2.5"]
    if missing(m["replay"]):
        return
    rows = [r for r in read_rows(m["replay"]) if r["workload"] == workload and r["window"] == window]
    if not rows:
        print("  note: replay window not found, skipping")
        return
    r = rows[0]
    wid, idle = r["window_id"], float(r["idle_w"])
    reqs = read_requests(m["replay"], {wid})[wid]
    pts = read_trace(m["replay"], {wid})[wid]
    t = np.array([float(p["t"]) for p in pts])
    pw = np.array([float(p["power_instant_w"]) for p in pts])
    starts, ends = ag.busy_spans(reqs)
    fig, ax = plt.subplots(figsize=(FULL, 2.15), layout="constrained")
    for s, e in zip(starts, ends):
        if e > t0 and s < t0 + span:
            ax.axvspan(max(s, t0), min(e, t0 + span), color="#f3dcc6", lw=0, zorder=0)
    sel = (t >= t0 - 0.05) & (t <= t0 + span + 0.05)
    ax.plot(t[sel], pw[sel], color=m["color"], lw=1.1, drawstyle="steps-post", zorder=3)
    ax.axhline(idle, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.axhline(idle + m["gap_w"], color=INK, lw=0.7, ls=(0, (1, 2)), zorder=2)
    ax.text(t0 + span + 0.08, idle, f"idle {idle:.0f} W", fontsize=6.5, color=MUTED, va="center")
    ax.text(t0 + span + 0.08, idle + m["gap_w"], f"idle + {m['gap_w']:g} W", fontsize=6.5, color=MUTED, va="center")
    # quiet-time power in the excerpt, from the samples
    quiet = []
    for a, b, p in zip(t[:-1], t[1:], pw[1:]):
        i = bisect.bisect_right(starts, b) - 1
        if t0 <= a < t0 + span and i >= 0 and ends[i] <= a and 0.3 <= a - ends[i] <= 1.3:
            quiet.append(p)
    nreq = sum(1 for q in reqs if t0 <= q["t_send"] < t0 + span)
    busy_frac = sum(max(0, min(e, t0 + span) - max(s, t0)) for s, e in zip(starts, ends)) / span
    print(f"  {nreq} requests, busy {100 * busy_frac:.0f}% of the excerpt; idle {idle:.1f} W; "
          f"power 0.3-1.3 s after a request {np.mean(quiet):.1f} W ({np.mean(quiet) - idle:+.1f} W above idle); "
          f"peak {pw[sel].max():.0f} W")
    ax.set_xlim(t0, t0 + span)
    ax.set_ylim(0, max(420, pw[sel].max() * 1.05))
    ax.set_xticks(np.arange(t0, t0 + span + 0.01, 1), [f"{v:g}" for v in np.arange(0, span + 0.01, 1)])
    ax.set_xlabel(f"Time (s), from t = {t0:g} s of a {float(r['seconds']):.0f} s RAG replay window at {float(r['rate']):g} request/s")
    ax.set_ylabel("GPU power (W)")
    ax.legend([Rectangle((0, 0), 1, 1, color="#f3dcc6"), Line2D([], [], color=m["color"], lw=1.1)],
              ["a request in flight", "NVML power reading (20 ms samples, 100 ms updates)"],
              loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    save(fig, "fig_g_trace")


def rate_replays():
    """Traced fixed-rate replays from Nov 10 on (the second A100 rate replays land here too):
    (model, gpu, rate) -> list of RAG windows' active J/request, their cached share, and the
    result directories (one per card) they came from."""
    out = defaultdict(list)
    hits = defaultdict(list)
    dirs = defaultdict(set)
    for p in sorted(glob.glob(os.path.join(RES, "*", "*_replay.csv"))):
        d = os.path.basename(os.path.dirname(p))
        date = d.split("_")[1] if "_" in d else ""
        if date < "2026-11-10":
            continue
        for r in read_rows(p):
            if r.get("workload") != "rag" or r.get("arrival") != "fixed" or int(r.get("other_procs") or 0):
                continue
            k = (model_of(p), gpu_of(p), float(r["rate"]))
            out[k].append(float(r["active_j_per_req"]))
            hits[k].append(float(r["hit_rate"]))
            dirs[k].add(d)
    return out, hits, dirs


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}


def fig_h_rate():
    """Energy per RAG request vs arrival rate: hold model, closed-loop pause points, replays."""
    print("\n[h] energy per RAG request vs arrival rate")
    m = MODELS["qwen2.5"]
    if missing(m["sweep"]):
        return
    fig, ax = plt.subplots(figsize=(COL, 2.55), layout="constrained")
    lam = np.logspace(np.log10(0.1), np.log10(10), 400)
    for j, key in enumerate(MODELS):
        mm = MODELS[key]
        if not os.path.exists(mm["sweep"]):
            continue
        rows = [r for r in ag.load_windows(mm["sweep"], {"decay-rag"}) if int(r["prefixes"]) == 1]
        base = [r for r in rows if float(r["think"]) == 0]
        E0 = mean(float(r["active_j_per_req"]) for r in base)
        reqs = read_requests(mm["sweep"], {r["window_id"] for r in base})
        busy = mean(q["t_done"] - q["t_send"] for v in reqs.values() for q in v)
        P, T = mm["gap_w"], mm["gap_s"]
        model = E0 + P * np.clip(1 / lam - busy, 0, T)
        ax.plot(lam, model, color=mm["color"], lw=1.2, zorder=2,
                label=f"{mm['label']} model: {E0:.1f} + {P:g}·min(1/λ − {busy:.2f}, {T:g}) J")
        # closed-loop pause windows: achieved rate n/seconds, one point per pause length
        by = defaultdict(list)
        for r in rows:
            by[float(r["think"])].append((int(r["n_requests"]) / float(r["seconds"]), float(r["active_j_per_req"])))
        xs, ys, lo, hi = [], [], [], []
        for th, v in sorted(by.items()):
            e = [b for _, b in v]
            c = ci_mean(e)
            xs.append(mean(a for a, _ in v)); ys.append(mean(e)); lo.append(mean(e) - c[0]); hi.append(c[1] - mean(e))
        ax.errorbar(xs, ys, yerr=[lo, hi], ls="", marker="o", color=mm["color"], ms=3.6, elinewidth=0.8, zorder=3)
        lam_lo, lam_hi = 1 / (busy + T), 1 / busy
        print(f"  {mm['label']}: E0 {E0:.2f} J (think 0, {len(base)} windows), busy {busy:.3f} s/request; "
              f"full tax ({P * T:.1f} J) below {lam_lo:.2f} req/s, none above {lam_hi:.2f} req/s")
        print("    closed-loop points: " + ", ".join(f"{a:.2f}/s {b:.1f} J" for a, b in zip(xs, ys)))
        if key == "qwen2.5":
            # the final_drafts formula uses 0.28 s, the RAG replay's busy time per request
            rr = [r for r in read_rows(mm["replay"]) if r["workload"] == "rag"]
            rq = read_requests(mm["replay"], {r["window_id"] for r in rr})
            busy_rep = sum(sum(e - s for s, e in zip(*ag.busy_spans(rq[r["window_id"]]))) for r in rr) / \
                sum(len(rq[r["window_id"]]) for r in rr)
            print(f"    note: RAG replay busy time {busy_rep:.3f} s/request (the 0.28 in final_drafts.tex); "
                  f"with it the tax vanishes above {1 / busy_rep:.2f} req/s and is full below {1 / (busy_rep + T):.2f}")
            ax.axvline(lam_lo, color=GREY, lw=0.6, ls=":", zorder=1)
            ax.axvline(lam_hi, color=GREY, lw=0.6, ls=":", zorder=1)
            ax.text(lam_lo * 0.93, 36, f"{lam_lo:.2f}/s", fontsize=6.3, color=MUTED, ha="right")
            ax.text(lam_hi * 1.07, 36, f"{lam_hi:.1f}/s", fontsize=6.3, color=MUTED, ha="left")
    reps, hits, dirs = rate_replays()
    for (mk, gpu, rate), e in sorted(reps.items()):
        c = ci_mean(e)
        if gpu != "A100":
            # the model curves are A100 fits; other GPUs' replays are not comparable here
            print(f"  replay {MODELS[mk]['label']} {gpu} {rate:g}/s: {mean(e):.1f} J/request, not drawn (A100-only figure)")
            continue
        ax.errorbar([rate * (1.04 if mk == "qwen3" else 0.96)], [mean(e)], yerr=[[mean(e) - c[0]], [c[1] - mean(e)]],
                    ls="", marker="D", ms=3.6, mfc="white", mec=MODELS[mk]["color"], mew=0.9,
                    color=MODELS[mk]["color"], elinewidth=0.8, zorder=4)
        n = len(dirs[(mk, gpu, rate)])
        cards = f"{NUMBER_WORDS.get(n, n)} {gpu}{'s' if n > 1 else ''}"
        print(f"  replay {MODELS[mk]['label']} {gpu} {rate:g}/s: {mean(e):.1f} J/request [{c[0]:.1f}, {c[1]:.1f}] "
              f"({len(e)} windows from {cards}, {100 * mean(hits[(mk, gpu, rate)]):.0f}% of prompt tokens cached)")
    if not any(r != 1.0 for (_, _, r) in reps):
        print("  note: no multi-rate replays yet (0.5/1/2/3 req/s runs); only the 1 req/s replay is shown")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="o", color=INK, ms=3.6),
                Line2D([], [], ls="", marker="D", mfc="white", mec=INK, ms=3.6)]
    labels += ["measured: back-to-back + pause (all hits)", "measured: A100 RAG replay (some misses)"]
    ax.legend(handles, labels, loc="upper right", fontsize=6.0, handlelength=1.5)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Arrival rate λ (requests/s, evenly spaced)")
    ax.set_ylabel("Energy per RAG request (J)")
    ax.set_ylim(30, 150)
    save(fig, "fig_h_rate")


def fig_i_text():
    """Real-text vs random-token prefixes (run_gaps.sh stage `text`, *_text.csv), when it exists."""
    print("\n[i] real-text vs random-token prompts")
    files = sorted(glob.glob(os.path.join(RES, "*", "*_text.csv")))
    if not files:
        print("  note: no *_text.csv under results/ yet, skipping")
        return
    for p in files:
        cells = defaultdict(list)
        for r in read_rows(p):
            if r["tag"] != "text" or int(r["cache_mismatches"]):
                continue
            cells[(r["source"], r["mode"], int(r["L"]), int(r["out"]), int(r["conc"]))].append(float(r["active_j_per_req"]))
        levels = sorted({(k[3], k[4]) for k in cells})
        fig, axes = plt.subplots(1, len(levels), figsize=(COL if len(levels) == 1 else FULL * 0.62, 2.3),
                                 layout="constrained", squeeze=False)
        for ax, (out, conc) in zip(axes[0], levels):
            Ls = sorted({k[2] for k in cells if k[3:] == (out, conc)})
            x = np.arange(len(Ls))
            for j, (src, col) in enumerate((("random", GREY), (("text"), MODELS[model_of(p)]["color"]))):
                for mode, fill in (("miss", True), ("hit", False)):
                    v = [cells.get((src, mode, L, out, conc)) for L in Ls]
                    mu = [mean(a) if a else np.nan for a in v]
                    off = (j - 0.5) * 0.4 + (0.0 if mode == "miss" else 0.0)
                    if mode == "miss":
                        ax.bar(x + off, mu, 0.38, color=col, label=f"{src}, miss")
                    else:
                        ax.scatter(x + off, mu, marker="_", s=80, color=INK, zorder=3,
                                   label="hit" if j == 0 else None)
                for L in Ls:
                    miss, hit, miss0 = (cells.get((src, md, LL, out, conc)) for md, LL in (("miss", L), ("hit", L), ("miss", 0)))
                    # L = 0 has no prefix, so the source makes no difference: the run only has it as random
                    miss0 = miss0 or cells.get(("random", "miss", 0, out, conc))
                    if L and miss and hit and miss0:
                        lo, hi = analyze.discount_ci(miss, hit, miss0)
                        print(f"  {os.path.basename(p)} {src:<6} out={out} c={conc} L={L}: E_miss {mean(miss):.2f} "
                              f"E_hit {mean(hit):.2f} D {analyze.discount(miss, hit, miss0):.3f} [{lo:.3f},{hi:.3f}] "
                              f"saved/token {analyze.saved(miss, hit) / L * 1e3:.2f} mJ")
            ax.set_xticks(x, [str(L) for L in Ls])
            ax.set_xlabel("Prefix length L (tokens)")
            ax.set_title(f"out {out}, c = {conc}")
            ax.grid(axis="x", visible=False)
        axes[0][0].set_ylabel("Energy per request (J)")
        axes[0][0].legend(loc="upper left")
        save(fig, f"fig_i_text_{gpu_of(p).lower()}_{model_of(p).replace('.', '')}")


def fig_j_gpus():
    """Gap cost vs pause across GPUs (H100 / A40 pause sweeps), when they exist."""
    print("\n[j] gap cost vs pause across GPUs")
    sweeps = []
    for p in sorted(glob.glob(os.path.join(RES, "*", "*.csv"))):
        if any(s in p for s in ("_ref.csv", "_replay.csv", "_text.csv", "_trace.csv")):
            continue
        with open(p, newline="") as f:
            head = next(csv.reader(f), [])
        if "think" in head and any(r["tag"].startswith("decay") for r in read_rows(p)):
            sweeps.append(p)
    if not any(gpu_of(p) != "A100" for p in sweeps):
        print("  note: only A100 pause sweeps so far (H100/A40 not in results/ yet), skipping")
        return
    # A100s first, and the card whose sweeps gave the gap-term constants (not a follow-up) as card 1
    sweeps.sort(key=lambda p: (gpu_of(p) != "A100", "followup" in p, p))
    fig, ax = plt.subplots(figsize=(COL, 2.7), layout="constrained")
    g = np.linspace(0, 5.2, 400)
    handles, labels = [], []
    card = defaultdict(int)
    for n, p in enumerate(sweeps):
        gpu, mk = gpu_of(p), model_of(p)
        shapes, points = gap_points(p)
        if len({a for a, _ in points}) < 3:
            continue
        card[(gpu, mk)] += 1
        # Is there a hold at all? Compare quiet power above idle soon after a request with
        # power long after it, from the trace of the 5 s pause windows. A flat offset with no
        # decay is idle-baseline drift (the card warming up), not a hold, and gets no fitted line.
        early = late = None
        if os.path.exists(p.removesuffix(".csv") + "_trace.csv"):
            d = decay_profile(p)
            if len(d["t"]):
                early = d["inst"][(d["t"] > 0.3) & (d["t"] < 1.3)].mean()
                late = d["inst"][d["t"] > 2.2].mean()
        has_hold = early is not None and early - late >= 5
        P, T, (plo, phi), (tlo, thi) = hold_fit_ci(points)
        col = GPU_COLORS.get(gpu, INK) if mk == "qwen2.5" else MODELS[mk]["color"]
        ls = "-" if card[(gpu, mk)] == 1 else (0, (1, 1.2))
        dx = 0.035 * (n - len(sweeps) / 2)
        for shape, pts in shapes.items():
            th, c, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(th + dx, c, yerr=[c - lo, hi - c], ls="", marker=SHAPE_MARKER.get(shape, "o"), color=col,
                        mfc=col if shape == (5440, 21) else "white", ms=3.4, elinewidth=0.7, zorder=3)
        who = f"{gpu}{' card ' + str(card[(gpu, mk)]) if gpu == 'A100' and mk == 'qwen2.5' else ''}"
        if mk != "qwen2.5":
            who += f" {MODELS[mk]['label']}"
        trace = f"; trace {early:.1f} W above idle at 0.3-1.3 s, {late:.1f} W after 2.2 s" if early is not None else ""
        if has_hold:
            ax.plot(g, P * np.minimum(g, T), color=col, lw=1.0, ls=ls, zorder=2)
            handles.append(Line2D([], [], color=col, ls=ls, marker="o", ms=3.4))
            labels.append(f"{who}: hold {P:.1f} W × {T:.2f} s")
            print(f"  {os.path.relpath(p, ROOT)}: {who} hold fit P={P:.1f} W [{plo:.1f},{phi:.1f}] "
                  f"T={T:.2f} s [{tlo:.2f},{thi:.2f}]{trace}")
        else:
            handles.append(Line2D([], [], color=col, ls="", marker="o", ms=3.4))
            drift = f"; +{late:.0f} W baseline drift" if late is not None and late >= 2 else ""
            labels.append(f"{who} (no hold{drift})")
            print(f"  {os.path.relpath(p, ROOT)}: {who} NO HOLD (no decay in the trace{trace}); "
                  f"a P*min(g,T) fit would give {P:.1f} W x {T:.2f} s, not drawn")
        print("    gap cost: " + "; ".join(f"{SHAPE_NAME.get(s, s)} " + ", ".join(f"{t:g}s {v:+.1f} J" for t, v, _, _ in pts)
                                         for s, pts in shapes.items()))
    handles += [Line2D([], [], ls="", marker="o", color=INK, ms=3.4),
                Line2D([], [], ls="", marker="s", color=INK, mfc="white", ms=3.4)]
    labels += ["RAG-shaped pauses", "agent-shaped pauses"]
    # Below the axes, so it covers none of the points (the no-hold GPUs sit low across all of g)
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=6, handlelength=1.6, columnspacing=1.0)
    ax.set_xlabel("Pause after each response, g (s)")
    ax.set_ylabel("Extra energy per request (J)")
    ax.set_xlim(-0.15, 5.3)
    save(fig, "fig_j_gap_gpus")


def fig_k_rate_test():
    """Out-of-sample rate test: the second A100's RAG replays at several rates vs the explicit
    model fitted on Qwen2.5 synthetic windows, without and with the gap term from the other
    A100's pause sweeps."""
    print("\n[k] out-of-sample rate test (second A100, RAG replays)")
    path = R("a100_2026-11-10_followup", "results_a100_replay.csv")
    m = MODELS["qwen2.5"]
    if missing(path, *m["train"]):
        return
    use_model("qwen2.5")
    train = fa.load(m["train"], "main")
    concs = sorted({w["conc"] for w in train})            # --load-term
    coef = fa.fit("explicit", train, concs)
    windows = [w for w in fa.load_heldout(path) if w["row"]["workload"] == "rag" and w["row"]["arrival"] == "fixed"]
    by = defaultdict(lambda: {"meas": [], "nogap": [], "gap": []})
    errs = {"nogap": [], "gap": []}
    for w in windows:
        n = int(w["row"]["n_requests"])
        meas = float(w["row"]["active_j"])
        base = fa.predict("explicit", coef, w["requests"], concs).sum()
        gap = fa.gap_energy(w, m["gap_w"], m["gap_s"])
        cell = by[float(w["row"]["rate"])]
        cell["meas"].append(meas / n)
        cell["nogap"].append(base / n)
        cell["gap"].append((base + gap) / n)
        errs["nogap"].append((base - meas) / meas)
        errs["gap"].append((base + gap - meas) / meas)
    rates = sorted(by)
    mae = {k: 100 * np.mean(np.abs(v)) for k, v in errs.items()}
    print(f"  {len(windows)} windows, explicit model fitted on {len(train)} synthetic windows (load term), "
          f"gap term {m['gap_w']:g} W x {m['gap_s']:g} s from the other A100's pause sweeps")
    print(f"  {'rate':>6} {'measured':>9} {'95% CI':>15} {'no gap':>8} {'with gap':>9}   (mean J/request over windows)")
    for r in rates:
        c = by[r]
        lo, hi = ci_mean(c["meas"])
        print(f"  {r:>4g}/s {mean(c['meas']):>9.1f} [{lo:>5.1f}, {hi:>5.1f}] {mean(c['nogap']):>8.1f} {mean(c['gap']):>9.1f}")
    print(f"  mean absolute error over windows: {mae['nogap']:.1f}% without gap term, {mae['gap']:.1f}% with")

    fig, ax = plt.subplots(figsize=(COL, 2.4), layout="constrained")
    x = np.array(rates)
    meas = [mean(by[r]["meas"]) for r in rates]
    ci = [ci_mean(by[r]["meas"]) for r in rates]
    ax.plot(x, [mean(by[r]["nogap"]) for r in rates], color=GREY, marker="s", ms=3.6, lw=1.2,
            label=f"explicit model, no gap term (MAE {mae['nogap']:.1f}%)", zorder=2)
    ax.plot(x, [mean(by[r]["gap"]) for r in rates], color=m["color"], marker="o", ms=3.6, lw=1.2,
            label=f"explicit + gap term {m['gap_w']:g} W × {m['gap_s']:g} s (MAE {mae['gap']:.1f}%)", zorder=3)
    ax.errorbar(x, meas, yerr=[[a - c[0] for a, c in zip(meas, ci)], [c[1] - a for a, c in zip(meas, ci)]],
                ls="", marker="D", ms=4, mfc="white", mec=INK, mew=0.9, color=INK, elinewidth=0.8,
                label="measured (3 windows, 95% CI)", zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(rates, [f"{r:g}" for r in rates])
    ax.minorticks_off()
    ax.set_xlim(min(rates) / 1.25, max(rates) * 1.25)
    ax.set_ylim(40, 140)
    ax.set_xlabel("Replay arrival rate (requests/s, fixed spacing)")
    ax.set_ylabel("Energy per RAG request (J)")
    ax.legend(loc="upper right", fontsize=6)
    save(fig, "fig_k_rate_test")


# ================================================================== diagrams
def _box(ax, x, y, w, h, text, fc="#ffffff", ec="#555555", fs=7, weight="normal", color=INK, lw=0.8, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.08
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, weight=weight, color=color, linespacing=1.3)


def _arrow(ax, x0, y0, x1, y1, color="#555555", lw=0.9, style="-|>", text=None, fs=6.3, toff=(0, 0.08)):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=1, shrinkB=1, mutation_scale=7))
    if text:
        ax.text((x0 + x1) / 2 + toff[0], (y0 + y1) / 2 + toff[1], text, ha="center", va="bottom", fontsize=fs, color=MUTED)


def _canvas(w, h, xmax, ymax):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def diag_conditions():
    print("\n[diagram] conditions Off / Miss / Hit")
    fig, ax = _canvas(COL - 0.07, 2.55, 10, 7.3)
    PRE, PRE_HIT, SUF, UNIQ = "#d9d9d9", "#f3dcc6", "#ffffff", MODELS["qwen2.5"]["color"]
    rows = [("Off", "cache disabled; same prefix every request, recomputed", False, False),
            ("Miss", "cache enabled; unique first token, so never found", True, False),
            ("Hit", "cache enabled; prefix found, read from the cache", False, True)]
    ys = [5.6, 3.5, 1.4]
    x0, wpre, wsuf = 0.15, 4.2, 1.0
    for (name, desc, uniq, hit), y in zip(rows, ys):
        ax.text(x0, y + 1.0, name, fontsize=8, weight="bold", va="bottom")
        ax.text(x0 + 0.95, y + 1.02, desc, fontsize=6.2, color=MUTED, va="bottom")
        ax.add_patch(Rectangle((x0, y), wpre, 0.8, fc=PRE_HIT if hit else PRE, ec="#555555", lw=0.7,
                               hatch="////" if hit else None))
        if uniq:
            ax.add_patch(Rectangle((x0, y), 0.25, 0.8, fc=UNIQ, ec="#555555", lw=0.7))
        ax.add_patch(Rectangle((x0 + wpre, y), wsuf, 0.8, fc=SUF, ec="#555555", lw=0.7))
        ax.text(x0 + wpre / 2, y + 0.4, "prefix (L tokens)" + (", cached" if hit else ", recomputed"),
                ha="center", va="center", fontsize=6.2, bbox=dict(fc="white", ec="none", pad=0.8) if hit else None)
        ax.text(x0 + wpre + wsuf / 2, y + 0.4, "suffix", ha="center", va="center", fontsize=6.2)
        ax.text(x0 + wpre + wsuf + 0.15, y + 0.4, "cached_tokens\n= " + ("L" if hit else "0"), fontsize=6,
                va="center", color=INK)
    # brackets on the right
    bx = 7.75

    def bracket(y_top, y_bot, label, sub):
        ax.plot([bx, bx + 0.2, bx + 0.2, bx], [y_top, y_top, y_bot, y_bot], color=INK, lw=0.8)
        ym = (y_top + y_bot) / 2
        ax.text(bx + 0.35, ym + 0.05, label, fontsize=6.6, weight="bold", va="bottom")
        ax.text(bx + 0.35, ym - 0.05, sub, fontsize=6, color=MUTED, va="top", linespacing=1.25)
    bracket(ys[0] + 0.4, ys[1] + 0.4, "cost of the\ncache being on", r"$\Delta_{on} = E_{Miss} - E_{Off}$")
    bracket(ys[1] + 0.25, ys[2] + 0.55, "value of\nreuse", "primary contrast,\ngives D(L)")
    ax.text(x0, 0.3, "Held fixed in all three: FCFS scheduling, token counts, ignore_eos output length,\n"
            "/flush_cache + one excluded warm-up per window, cached_tokens checked on every request.",
            fontsize=5.8, color=MUTED, va="bottom", linespacing=1.3)
    save(fig, "diagram_conditions")


def diag_pipeline():
    print("\n[diagram] measurement pipeline")
    fig, ax = _canvas(FULL - 0.06, 2.35, 20, 6.6)
    acc = "#f3dcc6"
    _box(ax, 0.1, 3.6, 3.3, 2.4, "Workloads\n\nsynthetic token IDs\n(Off / Miss / Hit, L, out)\n\nheld-out JSONL\n(ShareGPT, agent, RAG)", fs=6.3)
    _box(ax, 4.2, 3.6, 3.7, 2.4, "Load generator\n\nclosed loop: c requests\nin flight, ≥40 req and ≥30 s\n\nopen loop: fixed or\nPoisson arrivals (replay)", fs=6.3)
    _box(ax, 8.7, 3.6, 3.9, 2.4, "SGLang server\n\nradix cache on / off\nFCFS, page size 1,\nfixed chunked prefill\n/flush_cache + warm-up", fs=6.3, fc=acc)
    _box(ax, 13.4, 3.6, 3.0, 2.4, "Verification\n\nevery response's\ncached_tokens must\nmatch the condition,\nelse window rejected", fs=6.3)
    _box(ax, 17.2, 3.6, 2.7, 2.4, "Per-window\nresults CSV\n\n+ per-request\nJSONL", fs=6.3)
    _arrow(ax, 3.4, 4.8, 4.2, 4.8)
    _arrow(ax, 7.9, 4.8, 8.7, 4.8)
    _arrow(ax, 12.6, 4.8, 13.4, 4.8)
    _arrow(ax, 16.4, 4.8, 17.2, 4.8)
    # lower row: energy path
    _box(ax, 8.7, 0.35, 3.9, 2.2, "A100 GPU → NVML\n\ncumulative energy counter\n(read at window start/end,\nupdates every 100 ms)", fs=6.3)
    _box(ax, 4.2, 0.35, 3.7, 2.2, "Idle subtraction\n\nactive J = total J −\nidle W × duration\n(60 s idle per block)", fs=6.3)
    _box(ax, 13.4, 0.35, 3.0, 2.2, "Trace sampler\n(optional, 20 ms)\n\ncounter, power,\nSM clock", fs=6.3)
    _box(ax, 0.1, 0.35, 3.3, 2.2, "Analysis\n\nD(L), Δon (RQ1)\nEq. 2 fits (RQ2)\nhold fit, decay", fs=6.3)
    _arrow(ax, 10.65, 3.6, 10.65, 2.55, text="runs on", toff=(0.55, -0.15))
    _arrow(ax, 8.7, 1.45, 7.9, 1.45)
    _arrow(ax, 12.6, 1.45, 13.4, 1.45)
    _arrow(ax, 4.2, 1.45, 3.4, 1.45)
    _arrow(ax, 18.55, 3.6, 18.55, 0.12, style="-")
    _arrow(ax, 14.9, 0.35, 14.9, 0.12, style="-")
    _arrow(ax, 18.55, 0.12, 1.75, 0.12, style="-")
    _arrow(ax, 1.75, 0.12, 1.75, 0.35)
    ax.text(18.7, 1.45, "windows,\nrequest\ntimes", fontsize=6, color=MUTED, va="center")
    ax.text(14.85, 0.17, "power trace", fontsize=6, color=MUTED, va="bottom", ha="right")
    save(fig, "diagram_pipeline")


def diag_accounting():
    print("\n[diagram] Eq. 2 accounting variants")
    # fitted cached-token cost for the explicit variant, from the data
    ratios = {}
    for key in MODELS:
        if not missing(*MODELS[key]["train"]):
            e = heldout_errors(key) if os.path.exists(MODELS[key]["heldout"]) else None
            if e:
                ratios[key] = e["b"] / e["a"]
                print(f"  {MODELS[key]['label']}: explicit a {1e3 * e['a']:.2f} mJ, b {1e3 * e['b']:.2f} mJ, b/a {ratios[key]:+.3f}")
    fig, ax = _canvas(FULL - 0.06, 2.25, 20, 6.2)
    ax.text(10, 5.85, r"$\hat{E} \;=\;$ prefill term $\; + \; c_k\, n_{out} \; + \; d\, n_{out}\, n_{ctx}$"
            r"$\;\; + \;\;$ gap term $P \cdot \mathrm{min}(g,\, T)$ per quiet stretch (added for the final report)",
            ha="center", va="center", fontsize=7.5)
    rat = " / ".join(f"{100 * ratios[k]:+.1f}%".replace("-", "−") for k in MODELS if k in ratios)
    cols = [("cache-unaware", r"$a\,(n_{fresh} + n_{cached})$", "b = a", "cached token costs\nthe same as a fresh one", "100%"),
            ("pricing", r"$a\,(n_{fresh} + 0.1\, n_{cached})$", "b = 0.1a", "the API pricing rule", "10%"),
            ("FLOP-informed", r"$k \cdot \mathrm{FLOPs}_{prefill}(n_{fresh}, n_{cached})$", "1 parameter, k",
             "counts executed work; cached\ntokens add attention only", "implied by FLOPs"),
            ("explicit", r"$a\, n_{fresh} + b\, n_{cached}$", "a and b fitted", "measures what a cached\ntoken costs",
             f"fitted: {rat}" if rat else "fitted")]
    w, gap = 4.6, 0.33
    for i, (name, eq, constraint, note, cost) in enumerate(cols):
        x = 0.15 + i * (w + gap)
        fc = "#f3dcc6" if name == "explicit" else "#ffffff"
        ax.add_patch(FancyBboxPatch((x, 0.25), w, 4.85, boxstyle="round,pad=0,rounding_size=0.08", fc=fc,
                                    ec="#555555", lw=0.8))
        ax.text(x + w / 2, 4.65, name, ha="center", va="center", fontsize=7.5, weight="bold")
        ax.text(x + w / 2, 3.75, eq, ha="center", va="center", fontsize=7)
        ax.text(x + w / 2, 2.95, constraint, ha="center", va="center", fontsize=6.5, color=INK)
        ax.text(x + w / 2, 2.05, note, ha="center", va="center", fontsize=6.2, color=MUTED, linespacing=1.3)
        ax.plot([x + 0.3, x + w - 0.3], [1.35, 1.35], color="#dddddd", lw=0.6)
        ax.text(x + w / 2, 0.85, f"cached / fresh token cost:\n{cost}", ha="center", va="center", fontsize=6.2,
                linespacing=1.3)
    ax.text(0.15 + 3 * (w + gap) + w / 2, 0.02, "(Qwen2.5 / Qwen3, b/a)" if rat else "", ha="center",
            va="bottom", fontsize=5.6, color=MUTED)
    save(fig, "diagram_accounting")


def fig_m_motivation():
    """The introduction's example: one RAG request (5,440-token document, 21 output tokens) in three
    situations. The request itself is the measured back-to-back hit; reading the document is the
    fitted cost of a fresh token times its length; the waiting GPU is Eq. 3 at one request per second."""
    print("\n[m] motivating example (Qwen2.5-7B, RAG-shaped request)")
    m = MODELS["qwen2.5"]
    if missing(m["sweep"]):
        return
    L, a_fresh, service_s, rate = 5440, 0.0209, 0.229, 1.0      # tokens, J per fresh token (RQ2 fit), s, req/s
    hit = mean(float(r["active_j_per_req"]) for r in ag.load_windows(m["sweep"], {"decay-rag"})
               if float(r["think"]) == 0.0)
    read = a_fresh * L
    wait = m["gap_w"] * min(1.0 / rate - service_s, m["gap_s"])
    rows = [("Document read\nfrom scratch", hit, read, 0.0),
            ("Document cached,\nrequests back to back", hit, 0.0, 0.0),
            ("Document cached,\none request per second", hit, 0.0, wait)]
    fig, ax = plt.subplots(figsize=(COL, 1.45), layout="constrained")
    c_req, c_read, c_wait = m["color"], GREY, "#e9a35f"
    for i, (label, e_req, e_read, e_wait) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, e_req, 0.62, color=c_req, zorder=3)
        ax.barh(y, e_read, 0.62, left=e_req, color=c_read, zorder=3)
        ax.barh(y, e_wait, 0.62, left=e_req, color=c_wait, zorder=3)
        total = e_req + e_read + e_wait
        ax.text(total + 3, y, f"{total:.0f} J", va="center", fontsize=7.5, weight="bold")
        print(f"  {label.replace(chr(10), ' '):45s} {total:6.1f} J  (request {e_req:.1f}, read {e_read:.1f}, wait {e_wait:.1f})")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
    ax.set_xlim(0, 205)
    ax.set_xlabel("GPU energy for the same request (J)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (c_req, c_read, c_wait)]
    ax.legend(handles, ["the request itself", "reading the document", "GPU waiting"], loc="lower right",
              handlelength=0.9, handleheight=0.9, fontsize=6.5, borderaxespad=0.2)
    save(fig, "fig_m_motivation")


FIGURES = {"a": fig_a_discount, "b": fig_b_heldout_variants, "c": fig_c_heldout_groups, "d": fig_d_decay,
           "e": fig_e_gap_cost, "f": fig_f_2x2, "g": fig_g_trace, "h": fig_h_rate, "i": fig_i_text,
           "j": fig_j_gpus, "k": fig_k_rate_test, "m": fig_m_motivation, "conditions": diag_conditions, "pipeline": diag_pipeline, "accounting": diag_accounting}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help=f"comma-separated subset of: {', '.join(FIGURES)}")
    args = p.parse_args()
    keys = [k for k in args.only.split(",") if k] or list(FIGURES)
    for k in keys:
        if k not in FIGURES:
            p.error(f"unknown figure {k!r}")
        FIGURES[k]()


if __name__ == "__main__":
    main()
