"""Discrimination, calibration and paired bootstrap for out-of-fold survival predictions."""

from __future__ import annotations

import numpy as np
from lifelines import KaplanMeierFitter


def pair_matrices(time, event, fold=None):
    """comparable[i, j]: i is known to die before j. Pairs are limited to the same fold, because
    risks from separately fitted models are not on a shared scale."""
    t, e = np.asarray(time, float), np.asarray(event, bool)
    comp = e[:, None] & ((t[:, None] < t[None]) | ((t[:, None] == t[None]) & ~e[None]))
    if fold is not None:
        comp &= np.asarray(fold)[:, None] == np.asarray(fold)[None]
    return comp


def concordance_matrix(risk):
    r = np.asarray(risk, float)
    return (r[:, None] > r[None]) + 0.5 * (r[:, None] == r[None])


def c_index(time, event, risk, fold=None, weight=None) -> float:
    comp = pair_matrices(time, event, fold)
    w = np.ones(len(comp)) if weight is None else np.asarray(weight, float)
    return float(w @ (comp * concordance_matrix(risk)) @ w / (w @ comp @ w))


def bootstrap(time, event, risks: dict, folds, n: int = 1000, seed: int = 0) -> dict:
    """Paired patient bootstrap. risks[name] is (repeats, patients); folds is (repeats, patients).

    Returns {name: (estimate, draws)}; the same draws are used for every model, so differences pair.
    """
    comps = [pair_matrices(time, event, f).astype(np.float32) for f in folds]
    den = sum(comps)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(den), np.full(len(den), 1 / len(den)), size=n).astype(np.float32)
    w = np.vstack([np.ones(len(den), np.float32), w])
    d = ((w @ den) * w).sum(1)
    out = {}
    for name, r in risks.items():
        num = sum(c * concordance_matrix(x).astype(np.float32) for c, x in zip(comps, r))
        v = ((w @ num) * w).sum(1) / d
        out[name] = (float(v[0]), v[1:])
    return out


def brier(time, event, surv, day: float, censor_time, censor_event) -> float:
    """Brier score at `day`, reweighted for censoring (Graf et al., 1999)."""
    t, e, s = np.asarray(time, float), np.asarray(event, bool), np.asarray(surv, float)
    g = KaplanMeierFitter().fit(censor_time, 1 - np.asarray(censor_event))
    died, alive = (t <= day) & e, t > day
    w = np.zeros(len(t))
    w[died] = 1 / np.maximum(g.predict(np.maximum(t[died] - 1e-3, 0)).to_numpy(), 0.05)
    w[alive] = 1 / max(float(g.predict(day)), 0.05)
    return float(np.mean(w * (alive - s) ** 2))


def calibration(time, event, surv, day: float, groups: int = 4) -> list[dict]:
    """Mean predicted vs Kaplan-Meier observed survival at `day`, by predicted-survival group."""
    s = np.asarray(surv)
    q = np.argsort(np.argsort(s)) * groups // len(s)
    out = []
    for g in range(groups):
        m = q == g
        km = KaplanMeierFitter().fit(np.asarray(time)[m], np.asarray(event)[m])
        lo, hi = km.confidence_interval_survival_function_.loc[:day].iloc[-1]
        out.append({"predicted": float(s[m].mean()), "observed": float(km.predict(day)),
                    "low": float(lo), "high": float(hi), "n": int(m.sum())})
    return out
