"""
Fit statistics and a residual check for the accounting models of RQ2 (fit_accounting.py).

The report scores the models by held-out mean absolute percentage error. This script adds what a
regression is usually also judged by: R^2 on the training windows and on the held-out windows,
the bias (mean signed error), where the in-sample error sits, whether the residuals grow with
the size of the window, and how collinear the regressors are.

It reuses fit_accounting's own load/fit/predict and the file lists in make_figures.py, so it
describes exactly the fits behind Table "RQ2 mean absolute error".

  python fit_diagnostics.py
"""
from collections import defaultdict

import numpy as np

import make_figures as mf

fa = mf.fa


def r2(y, yhat):
    """Centred R^2: 1 - SS_res / SS_tot about the mean of y. The models have no intercept, so this
    is not guaranteed to be non-negative; it is still the usual 'share of variance explained'."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return 1.0 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def training_report(key):
    m = mf.MODELS[key]
    mf.use_model(key)
    train = fa.load(m["train"], "main")
    concs = sorted({w["conc"] for w in train})
    y = np.array([w["energy"] for w in train])
    print(f"\n=== {m['label']}: {len(train)} training windows, concurrency levels {concs}")
    print(f"  window energy per request: {y.min():.1f} to {y.max():.1f} J (median {np.median(y):.1f})")
    for v in fa.VARIANTS:
        X = np.array([fa.features(v, w, concs) for w in train], float)
        coef = fa.fit(v, train, concs)
        res = X @ coef - y
        rel = res / y
        print(f"  {v:<9} p={X.shape[1]}  R2={r2(y, X @ coef):.4f}  RMSE={np.sqrt((res ** 2).mean()):6.2f} J  "
              f"MAPE={100 * np.abs(rel).mean():5.1f}%  median |err|={100 * np.median(np.abs(rel)):4.1f}%  "
              f"bias={100 * rel.mean():+5.1f}%")
    # Residual structure of the explicit variant.
    v = "explicit"
    X = np.array([fa.features(v, w, concs) for w in train], float)
    coef = fa.fit(v, train, concs)
    fit_y = X @ coef
    res, rel = fit_y - y, (fit_y - y) / y
    scaled = X / np.linalg.norm(X, axis=0)
    print(f"  explicit: condition number of the column-scaled design matrix = {np.linalg.cond(scaled):.1f}")
    print(f"  explicit: Spearman(|residual in J|, fitted J) = {spearman(np.abs(res), fit_y):+.2f}   "
          f"Spearman(|relative residual|, fitted J) = {spearman(np.abs(rel), fit_y):+.2f}")
    small = y < 10.0
    print(f"  explicit: windows under 10 J/request: {small.sum()} of {len(y)}; their MAPE {100 * np.abs(rel[small]).mean():.1f}%, "
          f"the others {100 * np.abs(rel[~small]).mean():.1f}%")
    print(f"  explicit: mean residual of the windows under 10 J: {res[small].mean():+.2f} J "
          f"(measured mean {y[small].mean():.2f} J); of the others: {res[~small].mean():+.2f} J")
    one_hit = np.array([w["out"] == 1 and w["cached"] > 0 for w in train])
    print(f"  explicit: of the windows under 10 J, {int((small & one_hit).sum())} are 1-token Hit windows; "
          f"the rest have L = {sorted({w['L'] for w, s, h in zip(train, small, one_hit) if s and not h})}")
    for name, keyf in (("mode", lambda w: "hit" if w["cached"] else "miss/off"), ("out", lambda w: w["out"]),
                       ("conc", lambda w: w["conc"]), ("L", lambda w: w["L"])):
        groups = defaultdict(list)
        for w, r in zip(train, rel):
            groups[keyf(w)].append(r)
        cells = ", ".join(f"{k}: {100 * np.mean(g):+.1f}% (|{100 * np.mean(np.abs(g)):.1f}|, n={len(g)})"
                          for k, g in sorted(groups.items(), key=lambda kv: str(kv[0]).zfill(6)))
        print(f"  explicit residual by {name:<5} mean signed (mean abs): {cells}")


def heldout_report(key):
    m = mf.MODELS[key]
    h = mf.heldout_errors(key)
    y = np.array([float(w["row"]["active_j"]) / len(w["requests"]) for w in h["windows"]])
    print(f"\n--- {m['label']}: {len(y)} held-out windows, {y.min():.0f} to {y.max():.0f} J per request")
    for v in fa.VARIANTS:
        parts = []
        for name in ("nogap", "gap"):
            e = np.array(h[name][v])
            parts.append(f"{name}: R2={r2(y, y * (1 + e)):.3f} MAPE={100 * np.abs(e).mean():4.1f}% bias={100 * e.mean():+5.1f}%")
        print(f"  {v:<9} " + "   ".join(parts))


if __name__ == "__main__":
    for key in mf.MODELS:
        training_report(key)
    for key in mf.MODELS:
        heldout_report(key)
