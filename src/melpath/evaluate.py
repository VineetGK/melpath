"""Run the analysis in docs/analysis_plan.md and write results.json, predictions and figures."""

from __future__ import annotations

import json
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .cohort import SIGNATURES, load
from .metrics import bootstrap, brier, c_index, calibration
from .models import CLINICAL, MeanSlideCox, RidgeCox, SlideMIL

SIGS = [f"sig_{k}" for k in SIGNATURES]
FUSIONS = {"clinical+slide": ["clinical", "slide_mil"], "clinical+rna": ["clinical", "rna"],
           "all": ["clinical", "rna", "slide_mil"]}
PATCHES = 256
HORIZON = 730.5  # two years


class Dataset:
    def __init__(self, data: Path, device: str | None = None):
        p, rna, slides = load(data, "patients"), load(data, "rna_signatures"), load(data, "slides", None)
        files = {s: data / "features" / f"{s}.npz" for s in slides["slide_id"]}
        slides = slides[[files[s].exists() for s in slides["slide_id"]]]
        ids = sorted(set(p.index) & set(rna.index) & set(slides["patient_id"]))
        self.d = p.join(rna).loc[ids]
        self.p_all, self.rna_all = p, rna
        rng = np.random.default_rng(0)
        bags, self.sources = [], []
        for pid in ids:
            sids = sorted(slides.loc[slides["patient_id"] == pid, "slide_id"])
            f = np.concatenate([np.load(files[s])["features"] for s in sids])
            src = [(s, i) for s in sids for i in range(len(np.load(files[s])["coords"]))]
            if len(f) > PATCHES:  # patients with several slides: equal-sized random subset
                pick = rng.choice(len(f), PATCHES, replace=False)
                f, src = f[pick], [src[i] for i in pick]
            bags.append(f)
            self.sources.append(src)
        x = np.zeros((len(ids), PATCHES, bags[0].shape[1]), np.float32)
        m = np.zeros((len(ids), PATCHES), bool)
        for i, b in enumerate(bags):
            x[i, : len(b)], m[i, : len(b)] = b, True
        self.mean = np.stack([b.astype(np.float32).mean(0) for b in bags])
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bags, self.mask = torch.tensor(x, device=dev), torch.tensor(m, device=dev)
        self.t, self.e = self.d["time"].to_numpy(), self.d["event"].to_numpy()

    def subset(self, keep):
        o = object.__new__(Dataset)
        k = np.flatnonzero(keep)
        o.d, o.t, o.e, o.mean = self.d.iloc[k], self.t[k], self.e[k], self.mean[k]
        o.bags, o.mask = self.bags[k], self.mask[k]
        return o


def fit_base(ds, name, tr):
    """Fit one single-modality model on rows `tr`; return a scorer of row indices."""
    t, e = ds.t[tr], ds.e[tr]
    if name == "clinical":
        m = RidgeCox().fit(ds.d.iloc[tr][CLINICAL], t, e)
        return lambda i: m.risk(ds.d.iloc[i][CLINICAL])
    if name == "rna":
        m = RidgeCox().fit(ds.d.iloc[tr][SIGS], t, e)
        return lambda i: m.risk(ds.d.iloc[i][SIGS])
    if name == "slide_mean":
        m = MeanSlideCox().fit(ds.mean[tr], t, e)
        return lambda i: m.risk(ds.mean[i])
    m = SlideMIL().fit(ds.bags[tr], ds.mask[tr], t, e)
    return lambda i: m.risk(ds.bags[i], ds.mask[i])


def fold_ids(event, k, seed):
    """Random folds with deaths spread evenly across them."""
    rng = np.random.default_rng(seed)
    event = np.asarray(event)
    order = np.concatenate([rng.permutation(np.flatnonzero(event == v)) for v in np.unique(event)])
    out = np.empty(len(event), int)
    out[order] = np.arange(len(event)) % k
    return out


def cross_validate(ds, folds, seed, base=("clinical", "rna", "slide_mean", "slide_mil"), fusions=FUSIONS):
    """Out-of-fold risk per model, plus 2-year survival for Cox-type models.

    Fusion weights come from inner out-of-fold risks, so the stack never sees a base model's
    predictions on its own training patients, and never sees the outer test fold at all.
    """
    n = len(ds.t)
    risk = {m: np.full(n, np.nan) for m in [*base, *fusions]}
    surv = {m: np.full(n, np.nan) for m in ["clinical", *fusions]}
    for f in np.unique(folds):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        scorers = {m: fit_base(ds, m, tr) for m in base}
        for m in base:
            risk[m][te] = scorers[m](te)
        clin = RidgeCox().fit(ds.d.iloc[tr][CLINICAL], ds.t[tr], ds.e[tr])
        surv["clinical"][te] = clin.survival(ds.d.iloc[te][CLINICAL], HORIZON)
        need = sorted({p for v in fusions.values() for p in v})
        inner = fold_ids(ds.e[tr], 5, 1000 + seed)
        z = pd.DataFrame(index=range(len(tr)), columns=need, dtype=float)
        for g in range(5):
            a, b = np.flatnonzero(inner != g), np.flatnonzero(inner == g)
            for m in need:
                z.loc[b, m] = fit_base(ds, m, tr[a])(tr[b])
        ztest = pd.DataFrame({m: risk[m][te] for m in need})
        for name, parts in fusions.items():
            st = RidgeCox().fit(z[parts], ds.t[tr], ds.e[tr])
            risk[name][te], surv[name][te] = st.risk(ztest[parts]), st.survival(ztest[parts], HORIZON)
    return risk, surv


def summarise(boot, ref="clinical"):
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = {k: {"c_index": est, "ci": ci(d)} for k, (est, d) in boot.items()}
    for k, row in out.items():
        if k != ref and ref in boot:
            row["delta_vs_clinical"] = boot[k][0] - boot[ref][0]
            row["delta_ci"] = ci(boot[k][1] - boot[ref][1])
    return out


def site_folds(site: pd.Series, min_size: int = 20) -> np.ndarray:
    """Each large site is one fold; sites under `min_size` patients are pooled into one."""
    n = site.map(site.value_counts())
    return site.where(n >= min_size, "small_sites").to_numpy()


def external_rna(data: Path, p, rna, n=1000):
    """Freeze the RNA model on all TCGA patients with RNA, then score the DFCI cohort."""
    d = p.join(rna, how="inner")
    m = RidgeCox().fit(d[SIGS], d["time"], d["event"])
    x = load(data, "external_dfci")
    r = m.risk(x[SIGS])
    b = bootstrap(x["time"], x["event"], {"rna": [r]}, [np.zeros(len(x))], n)
    return {**summarise(b)["rna"], "n": len(x), "events": int(x["event"].sum()),
            "coefficients": m.cox.params_.to_dict()}


def subgroup(ds, keep, repeats, boots):
    """Refit and cross-validate clinical and slide models within a subset of patients."""
    sub = ds.subset(keep)
    folds = np.stack([fold_ids(sub.e, 5, s) for s in range(repeats)])
    risks: dict = {}
    for s in range(repeats):
        r, _ = cross_validate(sub, folds[s], s, base=("clinical", "slide_mean", "slide_mil"),
                              fusions={"clinical+slide": FUSIONS["clinical+slide"]})
        for k, v in r.items():
            risks.setdefault(k, []).append(v)
    return {"n": len(sub.t), "events": int(sub.e.sum()),
            **summarise(bootstrap(sub.t, sub.e, risks, folds, boots))}


def run(data: Path, out: Path, repeats: int = 5, boots: int = 1000):
    from .figures import make_figures

    t0 = clock.time()
    out.mkdir(exist_ok=True)
    ds = Dataset(data)
    print(f"{len(ds.t)} patients, {int(ds.e.sum())} deaths, on {ds.bags.device}", flush=True)
    folds = np.stack([fold_ids(ds.e, 5, s) for s in range(repeats)])
    risks, survs = {}, {}
    for s in range(repeats):
        r, v = cross_validate(ds, folds[s], s)
        for k in r:
            risks.setdefault(k, []).append(r[k])
        for k in v:
            survs.setdefault(k, []).append(v[k])
        print(f"repeat {s + 1}/{repeats} {clock.time() - t0:.0f}s", flush=True)
    res = {"n": len(ds.t), "events": int(ds.e.sum()), "sites": int(ds.d["site_code"].nunique()),
           "median_followup_days": float(np.median(ds.t)),
           "cross_validation": summarise(bootstrap(ds.t, ds.e, risks, folds, boots))}

    sf = site_folds(ds.d["site_code"])
    r, _ = cross_validate(ds, sf, 0)
    res["leave_site_out"] = summarise(bootstrap(ds.t, ds.e, {k: [v] for k, v in r.items()}, [sf], boots))
    res["leave_site_out_by_site"] = {
        str(s): {"n": int((sf == s).sum()), "events": int(ds.e[sf == s].sum()),
                 **{k: c_index(ds.t[sf == s], ds.e[sf == s], r[k][sf == s])
                    for k in ("clinical", "slide_mil", "clinical+slide")}} for s in np.unique(sf)}
    print(f"leave-site-out {clock.time() - t0:.0f}s", flush=True)

    res["two_year"] = {}
    for k, v in survs.items():
        s = np.mean(v, 0)
        res["two_year"][k] = {"brier": brier(ds.t, ds.e, s, HORIZON, ds.t, ds.e),
                              "calibration": calibration(ds.t, ds.e, s, HORIZON)}
    km = calibration(ds.t, ds.e, np.zeros(len(ds.t)), HORIZON, 1)[0]["observed"]
    res["two_year"]["no_model"] = {"brier": brier(ds.t, ds.e, np.full(len(ds.t), km), HORIZON, ds.t, ds.e)}

    res["external_rna_dfci"] = external_rna(data, ds.p_all, ds.rna_all, boots)

    slides = load(data, "slides", None)
    met = slides["slide_id"].str[13:15].ne("01").groupby(slides["patient_id"]).agg(["min", "max"])
    met = met.reindex(ds.d.index)
    same = ((met["min"] == met["max"]) & (met["max"] == ds.d["metastatic_sample"].astype(bool))).to_numpy()
    res["tissue_matched"] = subgroup(ds, same, repeats, boots)
    res["metastatic_tissue"] = subgroup(ds, ds.d["metastatic_sample"].eq(1).to_numpy(), repeats, boots)

    pred = pd.DataFrame({k: np.mean([pd.Series(x).rank(pct=True) for x in v], 0) for k, v in risks.items()},
                        index=ds.d.index).assign(time=ds.t, event=ds.e, site_fold=sf)
    pred.to_csv(out / "oof_risk_percentiles.csv")
    res["runtime_seconds"] = round(clock.time() - t0)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    make_figures(res, pred, out)
    print(json.dumps({k: res[k] for k in ("cross_validation", "leave_site_out", "external_rna_dfci",
                                          "tissue_matched", "metastatic_tissue")}, indent=1))
    return res
