"""
Summary of a reduced-sweep run made by large_model_modal.py (results/large_*/): what a recomputed
and a cached prefix token cost, the discount D with its 95% interval, and the hold fitted to the
pause sweep. Uses the same functions as analyze.py and analyze_gaps.py.

  python analyze_large.py results/large_2026-12-04_qwen2.5-14b results/large_2026-12-08_mistral-7b-v0.3
"""
import csv
import os
import sys

import analyze
import make_figures as mf

mean = analyze.mean


def summarize(folder):
    path = os.path.join(folder, "results_large.csv")
    rows = list(csv.DictReader(open(path, newline="")))
    cells, dropped = analyze.load(path, "large-discount")
    r0 = rows[0]
    print(f"\n=== {os.path.basename(folder)}")
    print(f"  GPU {r0['gpu']}, power limit {r0['power_limit_w']} W, {len(rows)} windows, "
          f"{sum(int(r['n_requests']) for r in rows)} requests, windows dropped for cache mismatch: {dropped}, "
          f"idle {float(r0['idle_w']):.1f} W")
    for out in (1, 128):
        z = cells[("miss", 0, out, 1)]
        for L in (2048, 8192):
            m, h = cells[("miss", L, out, 1)], cells[("hit", L, out, 1)]
            fresh = (mean(m) - mean(z)) / L * 1000
            cached = (mean(h) - mean(z)) / L * 1000
            d = analyze.discount(m, h, z)
            lo, hi = analyze.discount_ci(m, h, z)
            print(f"  out {out:3d}  L {L:4d}: Miss {mean(m):7.2f} J  Hit {mean(h):6.2f} J  L=0 {mean(z):6.2f} J | "
                  f"fresh {fresh:6.2f} mJ/token, cached {cached:5.2f} mJ/token ({100 * cached / fresh:4.2f}%), "
                  f"saved {fresh - cached:5.2f} mJ/token | D = {d:.3f} [{lo:.3f}, {hi:.3f}]  (n = {len(m)}, {len(h)}, {len(z)})")
    hold = os.path.join(folder, "results_large_hold.csv")
    if os.path.exists(hold):
        shapes, points = mf.gap_points(hold)
        P, T, (plo, phi), (tlo, thi) = mf.hold_fit_ci(points)
        base = [float(r["active_j_per_req"]) for r in mf.ag.load_windows(hold, {"decay-rag"}) if float(r["think"]) == 0.0]
        print(f"  hold: P = {P:.1f} W [{plo:.1f}, {phi:.1f}], T = {T:.2f} s [{tlo:.2f}, {thi:.2f}], "
              f"at most {P * T:.0f} J per gap; back-to-back RAG-shaped request {mean(base):.1f} J")
        for shape, pts in shapes.items():
            print("  pause -> extra J per request:", ", ".join(f"{t:g}s: {v:+.1f}" for t, v, _, _ in pts))


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        summarize(folder)
