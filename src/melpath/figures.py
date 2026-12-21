"""Report figures. Static PNGs with values labelled, so no reading depends on colour alone."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lifelines import KaplanMeierFitter

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
TIERS = ["#84b9f3", "#257de0", "#0e3d7e"]  # ordered light to dark: low, middle, high risk
LABELS = {"clinical": "Clinical", "rna": "RNA signatures", "slide_mean": "Slide, mean pooling",
          "slide_mil": "Slide, attention MIL", "clinical+slide": "Clinical + slide",
          "clinical+rna": "Clinical + RNA", "all": "Clinical + RNA + slide"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11, "figure.dpi": 150})


def _forest(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, sharex=True)
    names = [k for k in LABELS if k in res["cross_validation"]][::-1]
    panels = [("cross_validation", "Patient-level cross-validation"),
              ("leave_site_out", "Leave-site-out validation")]
    for ax, (key, title) in zip(axes, panels):
        for y, k in enumerate(names):
            r = res[key][k]
            color = ORANGE if k == "clinical" else BLUE
            ax.plot(r["ci"], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(r["c_index"], y, "o", color=color, ms=8)
            ax.annotate(f"{r['c_index']:.3f}", (r["c_index"], y), (0, 7), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.axvline(0.5, color=MUTED, lw=1)
        ax.set(title=title, xlabel="C-index with 95% interval (0.5 = chance)", ylim=(-0.6, len(names) - 0.3))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(names)), [LABELS[k] for k in names], color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig1_discrimination.png")
    plt.close(fig)


def _km(pred, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, k in zip(axes, ["clinical", "clinical+slide"]):
        tier = np.argsort(np.argsort(pred[k].to_numpy())) * 3 // len(pred)
        for g, (name, c) in enumerate(zip(["Low", "Middle", "High"], TIERS)):
            m = tier == g
            km = KaplanMeierFitter().fit(pred["time"][m] / 365.25, pred["event"][m])
            s = km.survival_function_.loc[:6].iloc[:, 0]
            ax.step(s.index, s, where="post", color=c, lw=2, label=f"{name} predicted risk (n={m.sum()})")
        ax.set(title=LABELS[k], xlabel="Years since tissue collection", ylim=(0, 1.02), xlim=(0, 6))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
    axes[0].set_ylabel("Overall survival")
    fig.tight_layout()
    fig.savefig(out / "fig2_survival_by_risk.png")
    plt.close(fig)


def _calibration(res, out):
    ks = [k for k in LABELS if k in res["two_year"]]
    fig, axes = plt.subplots(1, len(ks), figsize=(2.9 * len(ks), 3.3), sharex=True, sharey=True)
    for ax, k in zip(axes, ks):
        c = res["two_year"][k]["calibration"]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
        for g in c:
            ax.plot([g["predicted"]] * 2, [g["low"], g["high"]], color=BLUE, lw=2)
            ax.plot(g["predicted"], g["observed"], "o", color=BLUE, ms=8, mec="white", mew=1.5)
        ax.set(title=LABELS[k], xlabel="Predicted 2-year survival", xlim=(0.2, 1), ylim=(0.2, 1))
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Observed 2-year survival")
    fig.tight_layout()
    fig.savefig(out / "fig3_calibration.png")
    plt.close(fig)


def make_figures(res, pred, out: Path):
    _forest(res, out)
    _km(pred, out)
    _calibration(res, out)


def attention_figure(ds, data: Path, out: Path, cases: int = 4, show: int = 5):
    """Highest- and lowest-attention patches for held-out patients: a check, not an explanation."""
    from .cohort import load
    from .evaluate import fold_ids
    from .models import SlideMIL
    from .slides import load_manifest, read_slide

    f = fold_ids(ds.e, 5, 0)
    tr, te = np.flatnonzero(f != 0), np.flatnonzero(f == 0)
    net = SlideMIL().fit(ds.bags[tr], ds.mask[tr], ds.t[tr], ds.e[tr])
    risk, att = net.risk(ds.bags[te], ds.mask[te]), net.attention(ds.bags[te], ds.mask[te])
    single = np.array([len({s for s, _ in ds.sources[i]}) == 1 for i in te])
    order = [i for i in np.argsort(risk) if single[i]]
    pick = order[-(cases // 2):][::-1] + order[: cases // 2]
    slides, manifest = load(data, "slides", None).set_index("slide_id"), load_manifest(data / "raw/idc_slides.csv")
    fig, axes = plt.subplots(cases, 2 * show, figsize=(1.35 * 2 * show, 1.62 * cases))
    for row, i in zip(axes, pick):
        src = ds.sources[te[i]]
        rec = slides.loc[src[0][0]].to_dict() | {"slide_id": src[0][0]}
        patches = read_slide(rec, manifest=manifest)[0]
        rank = [j for j in np.argsort(att[i])[::-1] if j < len(src)]
        for ax, j in zip(row, rank[:show] + rank[-show:]):
            ax.imshow(patches[src[j][1]])
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        tag = "High" if i in pick[: cases // 2] else "Low"
        row[0].set_ylabel(f"{tag} risk\n{rec['patient_id'][5:]}", color=INK, fontsize=8)
    axes[0][0].set_title("Most attended patches", fontsize=10)
    axes[0][show].set_title("Least attended patches", fontsize=10)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig4_attention.png")
    plt.close(fig)
