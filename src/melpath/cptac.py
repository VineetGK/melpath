"""External test of the slide model in CPTAC-CM, a cohort the models and encoder never saw."""

from __future__ import annotations

import csv
import json
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imagecodecs
import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image

from .cohort import GDC, parse_stage
from .evaluate import PATCHES, Dataset, fold_ids, summarise
from .metrics import bootstrap
from .models import MeanSlideCox, RidgeCox, SlideMIL
from .net import RangeFile, cached_json, request
from .slides import MIRROR, PATCH, Encoder, sample_runs, tissue_fraction, tissue_mask

REDUCED = ["age_at_sampling", "male", "stage_ord"]
FIELD_UM = 120  # tissue width per patch, matching the TCGA patches
ITEM = b"\xfe\xff\x00\xe0"


def clinical(raw: Path) -> pd.DataFrame:
    with open(raw / "idc_cptac_slides.csv", newline="") as fh:
        ids = sorted({r["patient_id"] for r in csv.DictReader(fh)})
    j = cached_json(raw / "cptac_cases.json", "POST", f"{GDC}/cases", json={
        "filters": {"op": "in", "content": {"field": "submitter_id", "value": ids}},
        "size": 1000, "expand": "demographic,diagnoses,follow_ups"})
    rows = []
    for c in j["data"]["hits"]:
        g, dx = c.get("demographic") or {}, c.get("diagnoses") or [{}]
        main = next((d for d in dx if str(d.get("ajcc_pathologic_stage")).startswith("Stage")), dx[0])
        seen = [f.get("days_to_follow_up") or 0 for f in c.get("follow_ups", [])]
        seen += [d.get("days_to_last_follow_up") or 0 for d in dx]
        dead = g.get("vital_status") == "Dead"
        rows.append({
            "patient_id": c["submitter_id"], "vital": g.get("vital_status"),
            "time": g.get("days_to_death") if dead else max(seen, default=0), "event": float(dead),
            "age_at_sampling": (main.get("age_at_diagnosis") or np.nan) / 365.25,
            "male": {"male": 1.0, "female": 0.0}.get(g.get("gender") or g.get("sex_at_birth")),
            "stage": main.get("ajcc_pathologic_stage") or ""})
    d = pd.DataFrame(rows).set_index("patient_id").sort_index()
    d["time"] = pd.to_numeric(d["time"], errors="coerce")
    d["male"], d["stage_ord"] = d["male"].astype(float), parse_stage(d["stage"])
    return d[d["vital"].isin(["Dead", "Alive"]) & (d["time"] > 0)]


def parse_frames(blob: bytes, start: int, n: int) -> list[tuple[int, int]]:
    """(offset, length) of each encapsulated frame, by walking the DICOM item chain."""
    out, p = [], start
    for _ in range(n):
        if blob[p : p + 4] != ITEM:
            raise ValueError("broken DICOM item chain")
        size = struct.unpack("<I", blob[p + 4 : p + 8])[0]
        out.append((p + 8, size))
        p += 8 + size
    return out


def decode_tile(data: bytes) -> np.ndarray:
    """Decode a JPEG or JPEG 2000 tile, chosen by its leading bytes."""
    if data[:4] == b"\xff\x4f\xff\x51":
        return imagecodecs.jpeg2k_decode(data)
    return imagecodecs.jpeg8_decode(data)


def patch_layout(mpp: float, tile: int) -> tuple[int, int]:
    """(tiles per side, centre-crop in pixels) that give patches about FIELD_UM wide."""
    k = max(1, int(np.ceil(FIELD_UM / (tile * mpp) - 0.05)))
    return k, min(round(FIELD_UM / mpp), tile * k)


class Level:
    """One complete DICOM image layer. These files have no tile index, so the layer is read whole."""

    def __init__(self, key: str, size: int):
        f, step = RangeFile(MIRROR + key, size), 1 << 25
        with ThreadPoolExecutor(4) as ex:
            self.blob = b"".join(ex.map(lambda a: f.fetch(a, a + step), range(0, size, step)))
        f.close()
        ds = pydicom.dcmread(pydicom.filebase.DicomBytesIO(self.blob), stop_before_pixels=True)
        self.ds, self.w, self.h = ds, int(ds.TotalPixelMatrixColumns), int(ds.TotalPixelMatrixRows)
        self.tw, self.th = int(ds.Columns), int(ds.Rows)
        self.across = -(-self.w // self.tw)
        at = self.blob.index(b"\xe0\x7f\x10\x00OB\x00\x00\xff\xff\xff\xff" + ITEM)
        table = struct.unpack("<I", self.blob[at + 16 : at + 20])[0]
        self.frames = parse_frames(self.blob, at + 20 + table, int(ds.NumberOfFrames))
        self.mpp = float(ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing[0]) * 1000

    def tile(self, r: int, c: int) -> np.ndarray:
        o, n = self.frames[r * self.across + c]
        return decode_tile(self.blob[o : o + n])

    def image(self) -> np.ndarray:
        rows = -(-self.h // self.th)
        im = np.concatenate([np.concatenate([self.tile(r, c) for c in range(self.across)], 1)
                             for r in range(rows)])
        return im[: self.h, : self.w]


def read_slide(url: str, slide: str):
    """Same tissue rule, magnification and sampling as the TCGA reader."""
    xml = request("GET", MIRROR, params={"list-type": 2, "prefix": url.split("idc-open-data/")[1].rstrip("*")}).text
    files = sorted(zip(map(int, re.findall("<Size>(.*?)</Size>", xml)), re.findall("<Key>(.*?)</Key>", xml)))
    base = Level(files[-1][1], files[-1][0])
    small = None
    for size, key in files[:-1]:  # smallest tiled layer
        f = RangeFile(MIRROR + key, size)
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        f.close()
        if "VOLUME" in ds.ImageType:
            small = Level(key, size)
            break
    if small is None:
        raise ValueError("no overview layer")
    k, crop = patch_layout(base.mpp, base.tw)
    y0, x0 = (base.th * k - crop) // 2, (base.tw * k - crop) // 2
    overview, scale = small.image(), base.w / small.w
    nr, nc = base.h // (base.th * k), base.w // (base.tw * k)
    frac = tissue_fraction(tissue_mask(overview), nr, nc, base.th * k / scale, base.tw * k / scale)
    out = []
    for r, c, keep in sample_runs(frac, PATCHES, np.random.default_rng([0, zlib.crc32(slide.encode())])):
        for j in np.flatnonzero(keep):
            a = np.concatenate([np.concatenate([base.tile(r * k + y, (c + j) * k + x) for x in range(k)], 1)
                                for y in range(k)])
            a = a[y0 : y0 + crop, x0 : x0 + crop]
            how = Image.Resampling.BOX if k > 1 else Image.Resampling.BICUBIC
            out.append(np.asarray(Image.fromarray(a).resize((PATCH, PATCH), how)))
    if len(out) < 16:
        raise ValueError(f"only {len(out)} tissue patches found")
    return np.stack(out)[:PATCHES], overview, {"mpp": base.mpp, "field_um": crop * base.mpp, "mb": len(base.blob) / 1e6}


def extract(data: Path, workers: int = 2):
    d = clinical(data / "raw")
    print(f"{len(d)} patients with outcome, {int(d['event'].sum())} deaths", flush=True)
    d.to_csv(data / "external_cptac.csv")
    fdir, odir = data / "features_cptac", data / "overviews_cptac"
    fdir.mkdir(exist_ok=True)
    odir.mkdir(exist_ok=True)
    first: dict = {}
    with open(data / "raw" / "idc_cptac_slides.csv", newline="") as fh:
        for r in csv.DictReader(fh):  # sorted with tumor-marked slides first
            first.setdefault(r["patient_id"], r["url"])
    todo = [p for p in d.index if not (fdir / f"{p}.npz").exists()]
    enc, failed, done = Encoder(), {}, 0
    with ThreadPoolExecutor(workers) as ex:
        live = {ex.submit(read_slide, first[p], p): p for p in todo}
        for fut in as_completed(list(live)):
            p = live.pop(fut)
            try:
                patches, overview, info = fut.result()
                im = Image.fromarray(overview)
                im.thumbnail((1024, 1024))
                im.save(odir / f"{p}.jpg", quality=80)
                np.savez(fdir / f"{p}.npz", features=enc(patches).astype(np.float16), **info)
                done += 1
                print(f"{done}/{len(todo)} {p} n={len(patches)} {info['mb']:.0f} MB", flush=True)
            except Exception as e:  # noqa: BLE001 - one bad slide must not stop the run
                failed[p] = repr(e)
                print(f"FAILED {p}: {e!r}", flush=True)
    print({"done": done, "failed": failed})


def evaluate(data: Path, out: Path, boots: int = 1000) -> dict:
    """Train once on all TCGA patients, then score CPTAC with everything frozen."""
    ds = Dataset(data)
    d = pd.read_csv(data / "external_cptac.csv", index_col="patient_id")
    d = d[[(data / "features_cptac" / f"{p}.npz").exists() for p in d.index]]
    bags = [np.load(data / "features_cptac" / f"{p}.npz")["features"].astype(np.float32) for p in d.index]
    x = np.zeros((len(bags), PATCHES, bags[0].shape[1]), np.float32)
    m = np.zeros((len(bags), PATCHES), bool)
    for i, b in enumerate(bags):
        x[i, : len(b)], m[i, : len(b)] = b, True
    dev = ds.bags.device
    x, m, mean = torch.tensor(x, device=dev), torch.tensor(m, device=dev), np.stack([b.mean(0) for b in bags])

    mil = SlideMIL().fit(ds.bags, ds.mask, ds.t, ds.e)
    clin = RidgeCox().fit(ds.d[REDUCED], ds.t, ds.e)
    inner = fold_ids(ds.e, 5, 0)
    z = pd.DataFrame({"clinical": np.nan, "slide_mil": np.nan}, index=range(len(ds.t)))
    for g in range(5):
        a, b = np.flatnonzero(inner != g), np.flatnonzero(inner == g)
        z.loc[b, "clinical"] = RidgeCox().fit(ds.d.iloc[a][REDUCED], ds.t[a], ds.e[a]).risk(ds.d.iloc[b][REDUCED])
        z.loc[b, "slide_mil"] = SlideMIL().fit(ds.bags[a], ds.mask[a], ds.t[a], ds.e[a]).risk(ds.bags[b], ds.mask[b])
    stack = RidgeCox().fit(z, ds.t, ds.e)

    risk = {"clinical": clin.risk(d[REDUCED]), "slide_mil": mil.risk(x, m),
            "slide_mean": MeanSlideCox().fit(ds.mean, ds.t, ds.e).risk(mean)}
    risk["clinical+slide"] = stack.risk(pd.DataFrame({k: risk[k] for k in z}))
    b = bootstrap(d["time"], d["event"], {k: [v] for k, v in risk.items()}, [np.zeros(len(d))], boots)
    res = {"n": len(d), "events": int(d["event"].sum()), "train_n": len(ds.t), **summarise(b)}
    out.mkdir(exist_ok=True)
    (out / "external_slides.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res
