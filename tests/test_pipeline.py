import http.server
import threading

import numpy as np
import pandas as pd
import pytest
import torch
from lifelines.utils import concordance_index

from melpath import cohort, evaluate, metrics, models, slides
from melpath.net import RangeFile

rng = np.random.default_rng(0)


def fake_tcga():
    p = pd.DataFrame({
        "SUBMITTED_TUMOR_DX_DAYS_TO": ["0", "1000", "-2", "400", None, "10"],
        "AGE": ["50", "60", "70", "40", "50", "50"], "SEX": ["Male", "Female"] * 3,
        "AJCC_PATHOLOGIC_TUMOR_STAGE": ["Stage IIIC", "Stage 0", "I/II NOS", "Stage IV", None, "Stage I"],
        "BRESLOW_DEPTH": ["2", None, "1", "3", "1", "1"],
        "PRIMARY_MELANOMA_TUMOR_ULCERATION": ["YES", "NO", None, "NO", "NO", "NO"],
        "OS_MONTHS": ["24", "36", "12", "12", "12", "12"],
        "OS_STATUS": ["1:DECEASED", "0:LIVING", "1:DECEASED", "0:LIVING", "0:LIVING", None],
    }, index=[f"TCGA-{s}-000{i}" for i, s in enumerate("AABBCC")])
    s = pd.DataFrame({"patientId": p.index, "SAMPLE_TYPE": ["Primary", "Metastasis"] * 3})
    return p, s


def test_survival_clock_starts_at_tissue_collection():
    d, flow = cohort.clean_tcga(*fake_tcga())
    m = cohort.DAYS_PER_MONTH
    assert d["time"].tolist() == pytest.approx([24 * m, 36 * m - 1000, 12 * m])
    assert d["days_dx_to_sample"].tolist() == [0, 1000, 0]  # -2 days treated as same day
    # dropped: last contact before collection, no collection date, no vital status
    assert [n for _, n in flow] == [6, 5, 4, 3]


def test_stage_parsing_leaves_ambiguous_missing():
    s = cohort.parse_stage(pd.Series(["Stage IIIC", "Stage I", "Stage IB", "Stage IV", "Stage 0", "I/II NOS"]))
    assert s[:4].tolist() == [3, 1, 1, 4] and s[4:].isna().all()


def test_checks_reject_bad_data():
    d, _ = cohort.clean_tcga(*fake_tcga())
    sl, rna = pd.DataFrame({"slide_id": ["a", "b"]}), pd.DataFrame({"x": [1.0, 2.0]})
    cohort.check(d, sl, rna)
    for col, bad in [("time", -1), ("days_dx_to_sample", -30), ("age_at_sampling", 200), ("stage_ord", 7)]:
        with pytest.raises(ValueError):
            cohort.check(d.assign(**{col: bad}), sl, rna)


def test_c_index_matches_lifelines_and_respects_folds():
    t, e, r = rng.exponential(1, 200), rng.integers(0, 2, 200), rng.normal(size=200)
    assert metrics.c_index(t, e, r) == pytest.approx(concordance_index(t, -r, e))
    fold = np.repeat([0, 1], 100)
    shifted = r + fold * 100  # a scale shift between folds must not matter
    assert metrics.c_index(t, e, r, fold) == pytest.approx(metrics.c_index(t, e, shifted, fold))


def test_bootstrap_point_estimate_and_pairing():
    t, e, r = rng.exponential(1, 120), rng.integers(0, 2, 120), rng.normal(size=120)
    f = np.zeros((1, 120))
    b = metrics.bootstrap(t, e, {"a": [r], "b": [r * 2]}, f, 50)
    assert b["a"][0] == pytest.approx(metrics.c_index(t, e, r), abs=1e-5)
    assert np.allclose(b["a"][1], b["b"][1])  # same ranking, so zero difference in every draw


def test_brier_without_censoring_is_plain_mse():
    t, s = np.array([1.0, 2, 3, 4]), np.array([0.1, 0.2, 0.7, 0.9])
    want = np.mean((np.array([0, 0, 1, 1]) - s) ** 2)
    assert metrics.brier(t, np.ones(4), s, 2.5, t, np.ones(4)) == pytest.approx(want)


def test_cox_loss_matches_direct_calculation_with_ties():
    t = torch.tensor([1.0, 2, 2, 3, 4])
    e, r = torch.tensor([1.0, 1, 1, 0, 1]), torch.tensor([0.3, -0.2, 0.5, 0.1, 0.9])
    want = -sum(r[i] - torch.logsumexp(r[t >= t[i]], 0) for i in range(5) if e[i]) / e.sum()
    assert models.cox_loss(r, t, e).item() == pytest.approx(want.item(), abs=1e-5)


def make_bags(n, signal, dim=16):
    """Bags where a few patches carry risk; `signal`=0 gives pure noise."""
    risk = rng.normal(size=n)
    x = rng.normal(size=(n, 30, dim)).astype(np.float32)
    x[:, :6, 0] += 3
    x[:, :6, 1] += signal * risk[:, None]
    t = rng.exponential(np.exp(-1.5 * risk))
    return torch.tensor(x), torch.ones(n, 30, dtype=bool), t, np.ones(n), risk


def test_mil_finds_planted_signal_and_ignores_padding():
    x, m, t, e, _ = make_bags(300, 2.0)
    net = models.SlideMIL(seeds=1).fit(x[:200], m[:200], t[:200], e[:200])
    assert metrics.c_index(t[200:], e[200:], net.risk(x[200:], m[200:])) > 0.65
    pad = torch.cat([x[200:], torch.full((100, 5, 16), 99.0)], 1)
    pm = torch.cat([m[200:], torch.zeros(100, 5, dtype=bool)], 1)
    assert np.allclose(net.risk(x[200:], m[200:]), net.risk(pad, pm), atol=1e-4)


def noise_dataset(n=150):
    ds = object.__new__(evaluate.Dataset)
    x, m, t, *_ = make_bags(n, 0.0)
    ds.d = pd.DataFrame(rng.normal(size=(n, len(models.CLINICAL + evaluate.SIGS))),
                        columns=models.CLINICAL + evaluate.SIGS)
    ds.t, ds.e, ds.bags, ds.mask = t, rng.integers(0, 2, n).astype(float), x, m
    ds.mean = rng.normal(size=(n, 20))
    return ds


def test_no_leakage_pure_noise_scores_at_chance():
    """If test outcomes leaked anywhere in the nested stacking, noise would beat 0.5."""
    cs = []
    for s in range(3):
        ds = noise_dataset()
        f = evaluate.fold_ids(ds.e, 5, s)
        r, _ = evaluate.cross_validate(ds, f, s, base=("clinical", "rna", "slide_mean"),
                                       fusions={"clinical+rna": ["clinical", "rna"]})
        assert all(np.isfinite(v).all() for v in r.values())
        cs.append([metrics.c_index(ds.t, ds.e, v, f) for v in r.values()])
    assert np.abs(np.mean(cs, 0) - 0.5).max() < 0.07


def test_test_outcomes_do_not_change_test_predictions():
    ds = noise_dataset(100)
    f = evaluate.fold_ids(ds.e, 5, 0)
    kw = {"base": ("clinical", "rna"), "fusions": {"clinical+rna": ["clinical", "rna"]}}
    a, _ = evaluate.cross_validate(ds, f, 0, **kw)
    te = f == 0
    ds.t = np.where(te, rng.permutation(ds.t), ds.t)
    b, _ = evaluate.cross_validate(ds, f, 0, **kw)
    assert np.allclose(a["clinical+rna"][te], b["clinical+rna"][te])


def test_site_folds_never_split_a_site():
    site = pd.Series(["A"] * 25 + ["B"] * 30 + ["C"] * 5 + ["D"] * 3)
    assert pd.Series(evaluate.site_folds(site)).groupby(site).nunique().eq(1).all()


def test_tissue_mask_ignores_glass_and_pen():
    im = np.full((60, 90, 3), 240, np.uint8)
    im[10:50, 5:30] = (200, 120, 180)  # H&E
    im[10:50, 40:60] = (20, 160, 60)  # green pen
    m = slides.tissue_mask(im)
    assert m[20:40, 10:25].all() and not m[:, 38:].any()


def test_patch_sampling_stays_on_tissue_and_is_reproducible():
    frac = np.zeros((40, 70))
    frac[5:30, 10:60] = 1
    a = slides.sample_runs(frac, 100, np.random.default_rng(1))
    b = slides.sample_runs(frac, 100, np.random.default_rng(1))
    assert [(r, c) for r, c, _ in a] == [(r, c) for r, c, _ in b]
    assert sum(k.sum() for *_, k in a) >= 100
    assert all(frac[r, c + j] == 1 for r, c, k in a for j in np.flatnonzero(k))


def test_range_file_reads_exact_bytes():
    blob = rng.bytes(5000)

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = map(int, self.headers["Range"][6:].split("-"))
            self.send_response(206)
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            self.wfile.write(blob[a : b + 1])

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    f = RangeFile(f"http://127.0.0.1:{s.server_port}/x", len(blob), block=512)
    f.prefetch(600, 2000)
    f.seek(700)
    assert f.read(1500) == blob[700:2200]
    f.seek(-10, 2)
    assert f.read() == blob[-10:]
    s.shutdown()


def test_folds_balance_deaths_and_cover_everyone():
    e = np.array([1] * 53 + [0] * 48)
    f = evaluate.fold_ids(e, 5, 0)
    assert np.ptp(np.bincount(f)) <= 1 and np.ptp(np.bincount(f[e == 1])) <= 1


def test_frame_walk_finds_every_tile_and_rejects_corruption():
    from melpath.cptac import ITEM, parse_frames

    tiles = [rng.bytes(n) for n in (10, 24, 6)]
    blob = b"head" + b"".join(ITEM + len(t).to_bytes(4, "little") + t for t in tiles)
    assert [blob[o : o + n] for o, n in parse_frames(blob, 4, 3)] == tiles
    with pytest.raises(ValueError):
        parse_frames(blob, 5, 3)


def test_tissue_fraction_maps_mask_to_patches():
    mask = np.zeros((20, 30), bool)
    mask[:10, 10:20] = True
    assert slides.tissue_fraction(mask, 2, 3, 10, 10).tolist() == [[0, 1, 0], [0, 0, 0]]


def test_decode_tile_handles_both_formats():
    import imagecodecs

    from melpath.cptac import decode_tile

    im = np.zeros((64, 64, 3), np.uint8)
    im[:, :32] = (200, 120, 180)
    for data in (imagecodecs.jpeg8_encode(im, level=95), imagecodecs.jpeg2k_encode(im, codecformat="j2k", level=0)):
        assert np.abs(decode_tile(data)[:, 4:28].astype(int) - (200, 120, 180)).max() < 6


@pytest.mark.parametrize(("mpp", "tiles"), [(0.4942, 1), (0.3225, 2), (0.25, 2)])
def test_external_patches_cover_the_same_width_as_training_patches(mpp, tiles):
    from melpath.cptac import patch_layout

    k, crop = patch_layout(mpp, 240)
    assert k == tiles and 117 < crop * mpp < 122
