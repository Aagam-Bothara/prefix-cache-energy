"""
Figures for the Dec 3 talk, drawn for a projector: one message per chart, large type, and the
labels written on the plot instead of in a legend. They use the same result files and the same
analysis code as make_figures.py (the report figures); only the drawing differs.

Each figure is written to report/talk_figures/<name>.png at twice its size on a 1920x1080 slide.

  python make_talk_figures.py                  # everything
  python make_talk_figures.py --only trace,2x2
  python make_talk_figures.py --font-dir DIR   # folder holding FiraSans-*.ttf (else Arial)
"""
import argparse
import glob
import os
import statistics
from collections import defaultdict

import numpy as np

import make_figures as mf            # data sources, model constants and the shared computations
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ag, fa, analyze = mf.ag, mf.fa, mf.analyze
mean = statistics.fmean
OUT = os.path.join(mf.ROOT, "report", "talk_figures")
PX = 150                             # slide pixels per figure inch, so 13 pt type is 27 px on the slide

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # Qwen2.5 / the hold / Qwen3
INK, MUTED, GREY, LIGHT = "#191919", "#555555", "#8a8a8a", "#c2c2c2"
WASH = "#fde3d3"                     # light orange fill
BAND = "#e9eef5"                     # request-in-flight band
Q25 = mf.MODELS["qwen2.5"]


def style(font_dir=None):
    if font_dir:
        for p in glob.glob(os.path.join(font_dir, "FiraSans-*.ttf")):
            font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Fira Sans", "Arial", "DejaVu Sans"],
        "font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13.5, "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5, "legend.fontsize": 12.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": LIGHT,
        "axes.linewidth": 1.0, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 0,
        "text.color": INK, "axes.labelcolor": MUTED, "legend.frameon": False, "lines.linewidth": 2.4,
        "lines.markersize": 8, "errorbar.capsize": 0, "savefig.dpi": 2 * PX, "mathtext.default": "regular",
        "axes.labelpad": 8,
    })


def new(w, h):
    """A figure that is w x h pixels on the slide."""
    return plt.subplots(figsize=(w / PX, h / PX), layout="constrained")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"))
    w, h = fig.get_size_inches() * PX
    plt.close(fig)
    print(f"  -> report/talk_figures/{name}.png  ({w:.0f} x {h:.0f} px on the slide)")


def note(ax, x, y, text, **kw):
    kw.setdefault("fontsize", 13)
    kw.setdefault("color", INK)
    kw.setdefault("va", "center")
    return ax.text(x, y, text, **kw)


def arrow(ax, xy, xytext, color=MUTED):
    ax.annotate("", xy=xy, xytext=xytext,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=3, mutation_scale=16))


def rq1_cells():
    cells = {}
    for p in mf.RQ1_FILES:
        c, _ = analyze.load(p, "main")
        for k, v in c.items():
            cells.setdefault(k, v)
    return cells


# ================================================================== RQ1
def fig_rq1_energy():
    """Energy per request against prefix length for Off, Miss and Hit: 1 output token, c = 1."""
    print("\n[rq1_energy] energy per request vs prefix length (Qwen2.5-7B, out 1, c 1)")
    cells = rq1_cells()
    out, conc = 1, 1
    Ls = sorted(L for (m, L, o, c) in cells if m == "hit" and o == out and c == conc and L > 0)
    e = {m: {L: mean(cells[(m, L, out, conc)]) for L in [0] + Ls if (m, L, out, conc) in cells}
         for m in ("off", "miss", "hit")}
    base = e["miss"][0]
    per_miss = np.polyfit(Ls, [e["miss"][L] for L in Ls], 1)[0] * 1e3
    per_hit = np.polyfit(Ls, [e["hit"][L] for L in Ls], 1)[0] * 1e3
    print("  " + "  ".join(f"L={L}: off {e['off'][L]:.1f} miss {e['miss'][L]:.1f} hit {e['hit'].get(L, base):.2f}"
                           for L in [0] + Ls))
    print(f"  slope: miss {per_miss:.1f} mJ/token, hit {per_hit:.3f} mJ/token ({100 * per_hit / per_miss:.2f}%)")

    fig, ax = new(1180, 640)
    x = [0] + Ls
    ax.plot(x, [e["miss"][L] for L in x], color=MUTED, marker="o", zorder=3)
    ax.plot(x, [e["off"][L] for L in x], ls="", marker="o", ms=13, mfc="none", mec=MUTED, mew=1.6, zorder=2)
    ax.plot(x, [base] + [e["hit"][L] for L in Ls], color=BLUE, marker="o", zorder=4)
    top = e["miss"][Ls[-1]]
    ax.set_xlim(-150, 8192 * 1.02)
    ax.set_ylim(0, 195)
    ax.set_xticks([0, 1024, 2048, 4096, 8192], ["0", "1,024", "2,048", "4,096", "8,192"])
    ax.set_xlabel("Shared prefix length (tokens)")
    ax.set_ylabel("GPU energy per request (J)")
    note(ax, 4000, 128, "Miss and Off: prefix recomputed", ha="right", weight="semibold")
    note(ax, 4000, 114, f"{per_miss:.0f} mJ per prefix token", ha="right", color=MUTED)
    arrow(ax, (4700, 100), (4050, 121))
    note(ax, 5200, 34, "Hit: prefix read from the cache", weight="semibold", color=INK)
    note(ax, 5200, 20, f"{per_hit:.2f} mJ per prefix token", color=MUTED)
    note(ax, 8192, top + 10, f"{top:.0f} J", ha="center", weight="semibold")
    note(ax, 8192, e["hit"][Ls[-1]] + 10, f"{e['hit'][Ls[-1]]:.1f} J", ha="center", weight="semibold")
    note(ax, 300, 180, "filled dot: Miss      ring: Off (cache disabled)", color=MUTED, fontsize=12.5)
    save(fig, "rq1_energy")


def fig_rq1_discount():
    """D for every measured cell, grouped by output length and, inside a group, by concurrency."""
    print("\n[rq1_discount] D by output length and concurrency (Qwen2.5-7B)")
    cells = rq1_cells()
    outs, concs = (1, 128, 512), (1, 4, 16)
    fig, ax = new(1180, 640)
    ax.axhline(0.9, color=GREY, lw=1.6, ls=(0, (5, 4)), zorder=1)
    ticks, labels = [], []
    for gi, out in enumerate(outs):
        for ci, conc in enumerate(concs):
            xc = gi * 4 + ci
            ticks.append(xc)
            labels.append(f"{conc}")
            miss0 = cells.get(("miss", 0, out, conc))
            Ls = sorted(L for (m, L, o, c) in cells if m == "hit" and o == out and c == conc and L > 0)
            if out == 512 and conc == 1:
                note(ax, xc - 0.2, 1.0, "not\nresolved", ha="center", color=MUTED, fontsize=12)
                continue
            D = [analyze.discount(cells[("miss", L, out, conc)], cells[("hit", L, out, conc)], miss0) for L in Ls]
            CI = [analyze.discount_ci(cells[("miss", L, out, conc)], cells[("hit", L, out, conc)], miss0) for L in Ls]
            xs = xc + np.linspace(-0.3, 0.3, len(Ls))
            for xi, d, (lo, hi) in zip(xs, D, CI):
                ax.plot([xi, xi], [lo, hi], color=LIGHT, lw=1.6, zorder=2, solid_capstyle="butt")
            ax.plot(xs, D, ls="", marker="o", ms=7.5, color=BLUE, mec="white", mew=1.0, zorder=3)
            print(f"  out={out:<3} c={conc:<2} D {min(D):.3f}..{max(D):.3f}")
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.8, 10.8)
    ax.set_ylim(0.42, 1.16)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Discount D")
    ax.set_xlabel("Concurrent requests")
    for gi, out in enumerate(outs):
        note(ax, gi * 4 + 1, 1.12, f"{out} output token{'s' if out > 1 else ''}", ha="center", weight="semibold")
        if gi:
            ax.axvline(gi * 4 - 1, color="#e7e7e7", lw=1.0, zorder=0)
    note(ax, -0.6, 0.875, "0.90: what 10% pricing implies", va="top", color=MUTED, fontsize=12.5)
    note(ax, -0.6, 0.47, "One dot per prefix length (512 to 8,192 tokens, left to right). Bars: 95% CI.",
         color=MUTED, fontsize=12.5)
    save(fig, "rq1_discount")


# ================================================================== RQ2
VARIANT_NAME = {"unaware": "Cache-unaware", "pricing": "Pricing", "flops": "FLOP-informed", "explicit": "Explicit"}
VARIANT_RULE = {"unaware": "a cached token costs the same as a fresh one", "pricing": "a cached token costs 10% of a fresh one",
                "flops": "charge the prefill work actually executed", "explicit": "fit the cost of a cached token"}
MODEL_COLOR = {"qwen2.5": BLUE, "qwen3": AQUA}


def fig_rq2_variants():
    """Held-out mean absolute error of the four accounting variants (no gap term), both models."""
    print("\n[rq2_variants] held-out MAE by variant, no gap term")
    fig, ax = new(1664, 520)
    y = np.arange(len(fa.VARIANTS))[::-1] * 1.0
    h = 0.3
    for j, key in enumerate(mf.MODELS):
        e = mf.heldout_errors(key)
        mae = [100 * np.mean(np.abs(e["nogap"][v])) for v in fa.VARIANTS]
        yy = y + (h / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(yy, mae, h, color=MODEL_COLOR[key], zorder=3)
        for yi, v in zip(yy, mae):
            note(ax, v + 0.5, yi, f"{v:.1f}%", fontsize=12.5)
        print(f"  {mf.MODELS[key]['label']}: " + ", ".join(f"{v} {a:.1f}%" for v, a in zip(fa.VARIANTS, mae)))
    ax.set_yticks(y, [""] * len(y))
    for yi, v in zip(y, fa.VARIANTS):
        ax.annotate(VARIANT_NAME[v], xy=(0, yi), xytext=(-14, 10), textcoords="offset points", ha="right",
                    va="center", fontsize=13.5, weight="semibold", annotation_clip=False)
        ax.annotate(VARIANT_RULE[v], xy=(0, yi), xytext=(-14, -10), textcoords="offset points", ha="right",
                    va="center", fontsize=12.5, color=MUTED, annotation_clip=False)
    ax.set_xlim(0, 44)
    ax.set_ylim(-0.6, len(y) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean absolute error on held-out replays (%)")
    handles = [Rectangle((0, 0), 1, 1, color=MODEL_COLOR[k]) for k in mf.MODELS]
    ax.legend(handles, [mf.MODELS[k]["label"] for k in mf.MODELS], loc="lower right", handlelength=1.0,
              handleheight=1.0, bbox_to_anchor=(1.0, 0.02))
    fig.get_layout_engine().set(rect=(0.27, 0, 0.73, 1))
    save(fig, "rq2_variants")


def group_errors(key, which):
    e = mf.heldout_errors(key)
    out = []
    for wl, rate in mf.GROUP_ORDER:
        errs = [100 * er for er, win in zip(e[which]["explicit"], e["windows"])
                if win["row"]["workload"] == wl and float(win["row"]["rate"]) == rate]
        out.append(np.mean(errs))
    return out


def fig_puzzle():
    """Signed held-out error of the explicit model by workload and rate, before the gap term."""
    print("\n[puzzle] explicit model, signed held-out error by workload x rate, no gap term")
    fig, ax = new(1100, 620)
    x = np.arange(len(mf.GROUP_ORDER))
    w = 0.3
    ax.axvspan(-0.5, 0.5, color=WASH, lw=0, zorder=0)
    ax.axhline(0, color=GREY, lw=1.2, zorder=2)
    for j, key in enumerate(mf.MODELS):
        mu = group_errors(key, "nogap")
        xx = x + (w / 2 + 0.015) * (-1 if j == 0 else 1)
        ax.bar(xx, mu, w, color=MODEL_COLOR[key], zorder=3, label=mf.MODELS[key]["label"])
        note(ax, xx[0] - w / 2, mu[0] - 1.8, f"{mu[0]:.0f}%".replace("-", "−"), weight="semibold")
        print(f"  {mf.MODELS[key]['label']}: " + ", ".join(f"{mf.GROUP_LABEL[wl]} {r:g}/s {m:+.1f}%"
                                                         for (wl, r), m in zip(mf.GROUP_ORDER, mu)))
    ax.set_xticks(x, [f"{mf.GROUP_LABEL[wl]}\n{r:g} req/s" for wl, r in mf.GROUP_ORDER])
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(-36, 12)
    ax.set_yticks([-30, -20, -10, 0, 10], ["−30", "−20", "−10", "0", "+10"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Prediction error (%)")
    ax.tick_params(axis="x", length=0)
    note(ax, 5.45, -33.5, "below 0: the model predicts too little energy", ha="right", color=MUTED, fontsize=12.5)
    ax.legend(loc="upper right", handlelength=1.0, handleheight=1.0, ncol=2, columnspacing=1.2,
              bbox_to_anchor=(1.0, 1.02))
    save(fig, "puzzle")


# ================================================================== the hold
def fig_2x2():
    """1 or 20 cached prefixes, with and without a 0.7 s pause: energy per request (Qwen2.5)."""
    print("\n[2x2] prefixes x pause (Qwen2.5-7B, RAG-shaped)")
    cells = defaultdict(list)
    for r in ag.load_windows(Q25["sweep"], {"2x2"}):
        cells[(int(r["prefixes"]), float(r["think"]))].append(float(r["active_j_per_req"]))
    fig, ax = new(1000, 620)
    w = 0.34
    mu = {k: mean(v) for k, v in cells.items()}
    for gi, pre in enumerate((1, 20)):
        for j, (think, col) in enumerate(((0.0, GREY), (0.7, ORANGE))):
            xi = gi + (w / 2 + 0.015) * (-1 if j == 0 else 1)
            m = mu[(pre, think)]
            lo, hi = mf.ci_mean(cells[(pre, think)])
            ax.bar(xi, m, w, color=col, zorder=3)
            ax.plot([xi, xi], [lo, hi], color=INK, lw=1.6, zorder=4)
            note(ax, xi, hi + 4, f"{m:.1f} J", ha="center", weight="semibold")
    d_pause = analyze.saved(cells[(1, 0.7)], cells[(1, 0.0)])
    d_pre = analyze.saved(cells[(20, 0.0)], cells[(1, 0.0)])
    print("  cells: " + ", ".join(f"{k[0]} prefix/{k[1]:g} s: {v:.2f} J" for k, v in sorted(mu.items())))
    print(f"  pause effect {d_pause:+.2f} J; prefixes effect {d_pre:+.2f} J")
    ax.set_xticks([0, 1], ["1 cached prefix", "20 cached prefixes"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("GPU energy per request (J)")
    handles = [Rectangle((0, 0), 1, 1, color=GREY), Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(handles, ["back to back", "0.7 s pause after each response"], loc="upper left", handlelength=1.0,
              handleheight=1.0, ncol=2, columnspacing=1.4, bbox_to_anchor=(0.0, 1.03))
    save(fig, "2x2")


def fig_trace(t0=30.0, span=6.0):
    """Six seconds of the traced RAG replay at 1 request/s: power, requests, and the held power."""
    print(f"\n[trace] RAG replay at 1 req/s, t = {t0:g}-{t0 + span:g} s (Qwen2.5-7B)")
    r = [r for r in mf.read_rows(Q25["replay"]) if r["workload"] == "rag" and r["window"] == "0"][0]
    wid, idle = r["window_id"], float(r["idle_w"])
    reqs = mf.read_requests(Q25["replay"], {wid})[wid]
    pts = mf.read_trace(Q25["replay"], {wid})[wid]
    t = np.array([float(p["t"]) for p in pts]) - t0
    pw = np.array([float(p["power_instant_w"]) for p in pts])
    starts, ends = (np.array(v) - t0 for v in ag.busy_spans(reqs))
    sel = (t >= -0.05) & (t <= span + 0.05)
    t, pw = t[sel], pw[sel]
    fig, ax = new(1664, 520)
    busy = np.zeros(len(t), bool)
    for s, e in zip(starts, ends):
        if e > 0 and s < span:
            ax.axvspan(max(s, 0), min(e, span), color=BAND, lw=0, zorder=0)
            busy |= (t >= s - 0.02) & (t <= e + 0.1)      # the counter lags a request's end by ~0.1 s
    quiet_held = ~busy & (pw > idle) & (pw < idle + 60)   # leaves out a request's own power tailing off
    ax.fill_between(t, idle, pw, where=quiet_held, step="post", color=ORANGE, alpha=0.45, lw=0, zorder=2)
    ax.plot(t, pw, color=BLUE, lw=2.0, drawstyle="steps-post", zorder=3)
    ax.axhline(idle, color=GREY, lw=1.6, ls=(0, (5, 4)), zorder=1)
    ax.set_xlim(0, span)
    ax.set_ylim(0, 470)
    ax.set_xticks(np.arange(0, span + 0.01, 1))
    ax.set_xlabel("Time (s); one RAG request arrives every second")
    ax.set_ylabel("GPU power (W)")
    ax.grid(axis="x", visible=False)
    first = next(i for i, (s, e) in enumerate(zip(starts, ends)) if s >= 0)
    note(ax, (starts[first] + ends[first]) / 2, 440, "request\nin flight", ha="center", color=MUTED, fontsize=12.5)
    note(ax, span - 0.04, idle - 22, f"idle: {idle:.0f} W", ha="right", color=MUTED)
    quiet = pw[~busy]
    held = np.median(quiet[quiet > idle + 10])
    print(f"  idle {idle:.1f} W; median quiet power above the idle line {held:.0f} W (+{held - idle:.0f} W); peak {pw.max():.0f} W")
    gap = [(e, s2) for e, s2 in zip(ends, starts[1:]) if 0 < e and s2 < span]
    a, b = gap[1]                                 # the second quiet stretch: clear of the long request
    xm = (a + b) / 2
    note(ax, xm, 410, f"no request running, yet about {held - idle:.0f} W above idle", ha="center", weight="semibold")
    arrow(ax, (xm, held + 4), (xm, 388), color=INK)
    save(fig, "trace")


def fig_decay():
    """Power above idle against time since the last request finished, with the fitted hold."""
    print("\n[decay] power above idle after a request (Qwen2.5-7B, 5 s pauses)")
    d = mf.decay_profile(Q25["sweep"])
    fig, ax = new(800, 540)
    held = d["t"] >= 0.2                         # before that the request's own power is tailing off
    ax.fill_between(d["t"][held], 0, d["inst"][held], step="mid", color=ORANGE, alpha=0.45, lw=0, zorder=1)
    ax.plot(d["t"], d["inst"], color=BLUE, lw=2.4, drawstyle="steps-mid", zorder=3)
    ax.axhline(0, color=GREY, lw=1.2, zorder=2)
    ax.set_xlim(0, 3.5)
    ax.set_ylim(-6, 62)
    ax.set_xlabel("Time since the last request finished (s)")
    ax.set_ylabel("Power above idle (W)")
    plateau = d["inst"][(d["t"] > 0.3) & (d["t"] < 1.3)].mean()
    drop = d["t"][(d["t"] > 0.3) & (d["inst"] < plateau / 2)][0]
    note(ax, 0.28, 37, f"about {plateau:.0f} W above idle", weight="semibold")
    note(ax, 2.75, 7, "back at idle", ha="center", color=MUTED)
    note(ax, 0.22, 56, "request power tailing off", color=MUTED, fontsize=12.5)
    print(f"  {d['windows']} windows; {plateau:.1f} W above idle at 0.3-1.3 s; below half of that from {drop:.2f} s")
    save(fig, "decay")


def fig_sweep():
    """Extra energy per request against the pause after each response, with the fitted line."""
    print("\n[sweep] extra energy per request vs pause (Qwen2.5-7B)")
    shapes, points = mf.gap_points(Q25["sweep"])
    P, T = ag.hold_fit(points)
    fig, ax = new(800, 540)
    g = np.linspace(0, 5.3, 400)
    ax.plot(g, P * np.minimum(g, T), color=ORANGE, lw=2.6, zorder=2)
    for shape, pts in shapes.items():
        th, c, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(th, c, yerr=[c - lo, hi - c], ls="", marker=mf.SHAPE_MARKER[shape], color=INK, ms=8,
                    mfc=INK if shape == (5440, 21) else "white", mew=1.5, elinewidth=1.4, zorder=3)
    ax.set_xlim(-0.1, 5.3)
    ax.set_ylim(0, 58)
    ax.set_xlabel("Pause after each response (s)")
    ax.set_ylabel("Extra energy per request (J)")
    note(ax, 0.95, 12, f"{P:.1f} J per second\nof pause", color=INK)
    note(ax, 3.5, 31, f"flat at about 40 J\nafter {T:.2f} s", ha="center", weight="semibold")
    note(ax, 5.25, 5, "filled: RAG-shaped request\nopen: agent-shaped request", ha="right", color=MUTED, fontsize=12.5)
    print(f"  fit P={P:.1f} W, T={T:.2f} s, plateau {P * T:.1f} J")
    save(fig, "sweep")


def fig_rate_test():
    """Second A100, RAG replays at four rates: measured vs the model without and with the gap term."""
    print("\n[rate_test] out-of-sample rate test on the second A100")
    path = mf.R("a100_2026-11-10_followup", "results_a100_replay.csv")
    mf.use_model("qwen2.5")
    train = fa.load(Q25["train"], "main")
    concs = sorted({w["conc"] for w in train})
    coef = fa.fit("explicit", train, concs)
    by = defaultdict(lambda: {"meas": [], "nogap": [], "gap": []})
    errs = {"nogap": [], "gap": []}
    for w in fa.load_heldout(path):
        if w["row"]["workload"] != "rag" or w["row"]["arrival"] != "fixed":
            continue
        n, meas = int(w["row"]["n_requests"]), float(w["row"]["active_j"])
        base = fa.predict("explicit", coef, w["requests"], concs).sum()
        gap = fa.gap_energy(w, Q25["gap_w"], Q25["gap_s"])
        c = by[float(w["row"]["rate"])]
        c["meas"].append(meas / n); c["nogap"].append(base / n); c["gap"].append((base + gap) / n)
        errs["nogap"].append((base - meas) / meas); errs["gap"].append((base + gap - meas) / meas)
    rates = sorted(by)
    mae = {k: 100 * np.mean(np.abs(v)) for k, v in errs.items()}
    m = {k: [mean(by[r][k]) for r in rates] for k in ("meas", "nogap", "gap")}
    ci = [mf.ci_mean(by[r]["meas"]) for r in rates]
    for r, a, b, c in zip(rates, m["meas"], m["nogap"], m["gap"]):
        print(f"  {r:g}/s measured {a:.1f} J, no gap {b:.1f}, with gap {c:.1f}")
    print(f"  MAE {mae['nogap']:.1f}% without, {mae['gap']:.1f}% with")

    fig, ax = new(1100, 620)
    x = np.arange(len(rates))
    ax.plot(x, m["nogap"], color=GREY, marker="s", zorder=2)
    ax.plot(x, m["gap"], color=ORANGE, marker="o", zorder=3)
    ax.errorbar(x, m["meas"], yerr=[[a - c[0] for a, c in zip(m["meas"], ci)], [c[1] - a for a, c in zip(m["meas"], ci)]],
                ls="", marker="D", ms=10, mfc="white", mec=INK, mew=1.8, color=INK, elinewidth=1.6, zorder=4)
    ax.set_xticks(x, [f"{r:g}" for r in rates])
    ax.set_xlim(-0.35, len(rates) - 0.55)
    ax.set_ylim(40, 140)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Arrival rate (requests per second)")
    ax.set_ylabel("GPU energy per RAG request (J)")
    note(ax, 0.16, m["meas"][0] + 9, "measured (95% CI)", weight="semibold")
    note(ax, 1.22, 96, f"model with the gap term: error {mae['gap']:.1f}%", weight="semibold")
    note(ax, 0.1, 59, f"model without it: error {mae['nogap']:.1f}%", color=MUTED)
    save(fig, "rate_test")


def fig_gpus():
    """Power above idle after a request on the A100, the H100 and the A40."""
    print("\n[gpus] power above idle after a request, three GPUs")
    src = [("A100", Q25["sweep"], ORANGE, 2.6),
           ("A40", mf.R("a40_2026-11-10_followup", "results_a40.csv"), GREY, 2.2),
           ("H100", mf.R("h100_2026-11-10_followup", "results_h100.csv"), INK, 2.2)]
    fig, ax = new(900, 560)
    ax.axhline(0, color=LIGHT, lw=1.2, zorder=1)
    lab = {}
    for name, path, col, lw in src:
        d = mf.decay_profile(path)
        ok = d["t"] >= 0.2                      # the first 0.2 s is the request's own power tailing off
        ax.plot(d["t"][ok], d["inst"][ok], color=col, lw=lw, drawstyle="steps-mid", zorder=3 if name == "A100" else 2)
        early = d["inst"][(d["t"] > 0.3) & (d["t"] < 1.3)].mean()
        late = d["inst"][d["t"] > 2.2].mean()
        lab[name] = (early, late)
        print(f"  {name}: {d['windows']} windows, idle {d['idle']:.0f} W, {early:+.1f} W at 0.3-1.3 s, {late:+.1f} W after 2.2 s")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(-8, 48)
    ax.set_xlabel("Time since the last request finished (s)")
    ax.set_ylabel("Power above idle (W)")
    note(ax, 0.75, lab["A100"][0] + 6, "A100: held, then drops", weight="semibold")
    note(ax, 3.45, lab["A40"][1] + 5, "A40: flat, no step", ha="right", color=MUTED)
    note(ax, 3.45, lab["H100"][1] - 5, "H100: at idle straight away", ha="right", color=INK)
    save(fig, "gpus")


def fig_serving():
    """Energy per RAG request against arrival rate on the A100: the request plus the hold."""
    print("\n[serving] energy per RAG request vs arrival rate (Qwen2.5-7B, A100)")
    rows = [r for r in ag.load_windows(Q25["sweep"], {"decay-rag"}) if int(r["prefixes"]) == 1]
    base = [r for r in rows if float(r["think"]) == 0]
    E0 = mean(float(r["active_j_per_req"]) for r in base)
    reqs = mf.read_requests(Q25["sweep"], {r["window_id"] for r in base})
    busy = mean(q["t_done"] - q["t_send"] for v in reqs.values() for q in v)
    P, T = Q25["gap_w"], Q25["gap_s"]
    lam_lo, lam_hi = 1 / (busy + T), 1 / busy
    lam = np.logspace(np.log10(0.1), np.log10(10), 500)
    total = E0 + P * np.clip(1 / lam - busy, 0, T)
    by = defaultdict(list)
    for r in rows:
        by[float(r["think"])].append((int(r["n_requests"]) / float(r["seconds"]), float(r["active_j_per_req"])))
    xs = [mean(a for a, _ in v) for _, v in sorted(by.items())]
    ys = [mean(b for _, b in v) for _, v in sorted(by.items())]
    print(f"  E0 {E0:.1f} J, busy {busy:.3f} s, full hold below {lam_lo:.2f}/s, none above {lam_hi:.2f}/s")

    fig, ax = new(1100, 620)
    ax.fill_between(lam, 0, E0, color="#dbe9fb", lw=0, zorder=1)
    ax.fill_between(lam, E0, total, color=ORANGE, alpha=0.45, lw=0, zorder=1)
    ax.plot(lam, total, color=INK, lw=2.4, zorder=3)
    ax.plot(xs, ys, ls="", marker="o", ms=9, color=INK, mec="white", mew=1.2, zorder=4)
    for v in (lam_lo, lam_hi):
        ax.axvline(v, color=GREY, lw=1.4, ls=(0, (5, 4)), zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.1, 10)
    ax.set_ylim(0, 128)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Arrival rate (requests per second, evenly spaced)")
    ax.set_ylabel("GPU energy per RAG request (J)")
    note(ax, 0.25, 30, f"the request itself: {E0:.1f} J", ha="center", color=INK)
    note(ax, 0.25, 81, "hold: up to about 40 J", ha="center", weight="semibold")
    note(ax, 0.25, 116, "full hold", ha="center", color=MUTED)
    note(ax, 1.65, 116, "part of the hold", ha="center", color=MUTED)
    note(ax, 6.6, 116, "no hold", ha="center", color=MUTED)
    note(ax, lam_lo * 1.06, 8, f"{lam_lo:.2f}/s", color=MUTED, fontsize=12.5)
    note(ax, lam_hi * 1.06, 8, f"{lam_hi:.1f}/s", color=MUTED, fontsize=12.5)
    save(fig, "serving")


# ================================================================== routing on two GPUs
ROUTE_FILES = [os.path.join(mf.ROOT, "results", d, "results_route.csv")
               for d in ("route_2026-12-04", "route_2026-12-04_rag_seed1")]
ROUTE_POLICIES = [("spread", "alternate", GREY), ("affinity", "by\nprefix", BLUE),
                  ("pack-spill", "pack,\nspill", LIGHT), ("pack", "pack", LIGHT)]


def fig_routing():
    """Active energy per RAG request under four routing policies on two A100s, at 1 and 2 requests/s."""
    import csv
    print("\n[routing] two A100 SXM4 cards, RAG workload, Qwen2.5-7B")
    cells = defaultdict(list)
    for path in ROUTE_FILES:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["tag"].startswith("route"):
                    cells[(r["policy"], float(r["rate"]))].append(float(r["active_j_per_req"]))
    # The comparison is paired within each window, so the bars carry no interval of their own: the
    # spread between windows is much larger than the uncertainty of the difference between policies.
    fig, ax = new(1100, 620)
    w = 0.2
    ticks, labels = [], []
    for gi, rate in enumerate((1.0, 2.0)):
        for j, (pol, label, col) in enumerate(ROUTE_POLICIES):
            v = cells[(pol, rate)]
            xi = gi * 1.05 + (j - 1.5) * (w + 0.025)
            m = mean(v)
            ax.bar(xi, m, w, color=col, zorder=3)
            note(ax, xi, m + 4.5, f"{m:.0f} J", ha="center", weight="semibold")
            ticks.append(xi)
            labels.append(label)
            print(f"  {pol:10s} {rate:g}/s: {m:6.1f} J  n={len(v)}")
        note(ax, gi * 1.05, 124, f"{rate:g} request{'s' if rate > 1 else ''} per second", ha="center", color=MUTED,
             fontsize=13.5)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.55, 1.6)
    ax.set_ylim(0, 132)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, labelsize=12)
    ax.set_ylabel("GPU energy per request (J)")
    save(fig, "routing")



FIGS = {"rq1_energy": fig_rq1_energy, "rq1_discount": fig_rq1_discount, "rq2_variants": fig_rq2_variants,
        "puzzle": fig_puzzle, "2x2": fig_2x2, "trace": fig_trace, "decay": fig_decay, "sweep": fig_sweep,
        "rate_test": fig_rate_test, "gpus": fig_gpus, "serving": fig_serving, "routing": fig_routing}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--font-dir", default=os.path.join(OUT, "fonts"))
    args = ap.parse_args()
    style(args.font_dir)
    want = [s for s in args.only.split(",") if s] or list(FIGS)
    for name in want:
        FIGS[name]()
