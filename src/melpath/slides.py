"""Remote whole-slide reading, tissue detection, tile sampling and feature extraction.

Slides are never stored. For each one we fetch the file index, a small overview layer and a random
set of tissue tiles at about 0.5 microns/pixel (20x), then keep only the encoder features.

The index and overview come from the GDC. Tiles come from the Imaging Data Commons mirror, which is
about ten times faster per request. Its DICOM files carry no tile index, but they hold the same JPEG
tiles in the same order, each with a fixed-size header added, so positions follow from the GDC index.
Every tile's marker and length are checked on read, and any mismatch falls back to the GDC.
"""

from __future__ import annotations

import csv
import re
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imagecodecs
import numpy as np
import pydicom
import tifffile
from PIL import Image

from .cohort import GDC
from .net import RangeFile, request

ENCODER = "owkin/phikon"
PATCH = 224
TARGET_MPP = 0.5
RUN = 16  # neighbouring patches per network request
MIRROR = "https://idc-open-data.s3.amazonaws.com/"
REQUESTS = 6  # parallel requests per slide
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def slide_mpp(description: str) -> float:
    for pat, f in [(r"MPP = ([\d.]+)", float), (r"AppMag = ([\d.]+)", lambda v: 10 / float(v))]:
        m = re.search(pat, description)
        if m:
            return f(m.group(1))
    raise ValueError("slide has no resolution metadata")


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    """Stained tissue: saturated relative to the slide's own background, not pen or black edge."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import disk, opening

    x = rgb.astype(np.float32)
    hi, lo = x.max(-1), x.min(-1)
    sat = (hi - lo) / np.maximum(hi, 1)
    ok = hi > 40
    cut = np.clip(threshold_otsu(sat[ok]), 0.05, 0.25) if ok.any() else 1
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    pen = (g > r + 10) | ((b > r + 60) & (r < 100))  # H&E is never greener than it is red
    return opening((sat > cut) & ok & ~pen, disk(1))


def tissue_fraction(mask, rows: int, cols: int, h: float, w: float) -> np.ndarray:
    """Share of tissue in each patch position; h, w are the patch size in mask pixels."""
    out = np.zeros((rows, cols), np.float32)
    for r in range(rows):
        y = int(r * h)
        band = mask[y : max(int((r + 1) * h), y + 1)]
        for c in range(cols):
            x = int(c * w)
            v = band[:, x : max(int((c + 1) * w), x + 1)]
            out[r, c] = v.mean() if v.size else 0
    return out


def sample_runs(tissue: np.ndarray, n_patches: int, rng, run: int = RUN, min_frac=0.5):
    """Pick random horizontal runs of patches; return [(row, col, keep flags)].

    `tissue` holds the tissue fraction of each patch position. Reading neighbours together cuts
    the number of requests while the runs stay spread at random over the tissue.
    """
    rows, cols = tissue.shape
    good = tissue >= min_frac
    starts = [(r, c) for r in range(rows) for c in range(0, cols, run) if good[r, c : c + run].any()]
    out, total = [], 0
    for i in rng.permutation(len(starts)):
        r, c = starts[i]
        keep = good[r, c : c + run]
        out.append((r, c, keep))
        total += int(keep.sum())
        if total >= n_patches:
            break
    return out


class GdcTiles:
    """Level-0 tiles read from the original SVS."""

    name = "gdc"

    def __init__(self, f: RangeFile, page):
        self.f, self.page = f, page
        self.off, self.cnt = np.array(page.dataoffsets, np.int64), np.array(page.databytecounts, np.int64)
        self.tables = page.jpegtables

    def decode(self, data, i):
        return np.asarray(self.page.decode(data, i, jpegtables=self.tables)[0])[0]


class MirrorTiles:
    """The same tiles read from the Imaging Data Commons DICOM copy."""

    name = "idc"

    def __init__(self, urls: list[str], slide_id: str, page):
        self.page, cnt = page, np.array(page.databytecounts, np.int64)
        for url in urls:
            prefix = url.split("idc-open-data/")[1].rstrip("*")
            xml = request("GET", MIRROR, params={"list-type": 2, "prefix": prefix}).text
            files = zip(re.findall("<Key>(.*?)</Key>", xml), map(int, re.findall("<Size>(.*?)</Size>", xml)))
            key, size = max(files, key=lambda kv: kv[1])
            self.f = RangeFile(MIRROR + key, size)
            ds = pydicom.dcmread(self.f, stop_before_pixels=True)
            if ds.ContainerIdentifier == slide_id:
                break
            self.f.close()
        else:
            raise ValueError("slide not in mirror")
        if (ds.NumberOfFrames != len(cnt) or ds.DimensionOrganizationType != "TILED_FULL"
                or ds.TotalPixelMatrixColumns != page.imagewidth or (cnt == 0).any()):
            raise ValueError("mirror layout differs from SVS")
        first = self.f.tell() + 20  # pixel data tag (12 bytes) and empty offset table (8)
        self.f.seek(first)
        length = struct.unpack("<I", self.f.read(8)[4:])[0]
        for extra in (length - int(cnt[0]), length - int(cnt[0]) - 1):  # lengths are padded to even
            n = cnt + extra
            n += n % 2
            off = first + np.r_[0, np.cumsum(n + 8)][:-1]
            if n[0] == length and off[-1] + 8 + n[-1] <= size and self._ok(off[-1], n[-1]):
                break
        else:
            raise ValueError("mirror tile positions do not line up")
        self.off, self.cnt = off, n + 8

    def _ok(self, off, n):
        return self.f.fetch(int(off), int(off) + 8) == b"\xfe\xff\x00\xe0" + struct.pack("<I", int(n))

    def decode(self, data, i):
        if data[:8] != b"\xfe\xff\x00\xe0" + struct.pack("<I", len(data) - 8):
            raise ValueError("mirror tile check failed")
        if self.page.compression == 7:
            return imagecodecs.jpeg8_decode(data[8:])
        return np.asarray(self.page.decode(data[8:], i)[0])[0]  # JPEG 2000 tiles


def _read_tiles(src, page, row: int, c0: int, c1: int) -> np.ndarray:
    """Decode tiles row,[c0,c1) into one strip, using one request where they are contiguous."""
    th, tw = page.tilelength, page.tilewidth
    across = -(-page.imagewidth // tw)
    idx = [row * across + c for c in range(c0, c1)]
    off, cnt = [int(src.off[i]) for i in idx], [int(src.cnt[i]) for i in idx]
    lo, hi = min(off), max(o + n for o, n in zip(off, cnt))
    blob = src.f.fetch(lo, hi) if hi - lo < 2 * sum(cnt) + 65536 else None
    strip = np.full((th, tw * len(idx), 3), 255, np.uint8)
    for j, (i, o, n) in enumerate(zip(idx, off, cnt)):
        if n == 0:
            continue
        a = src.decode(blob[o - lo : o - lo + n] if blob else src.f.fetch(o, o + n), i)
        strip[: a.shape[0], j * tw : j * tw + a.shape[1]] = a
    return strip


def load_manifest(path: Path) -> dict[tuple[str, str], list[str]]:
    """(patient, 'DX1') -> candidate mirror URLs. The slide barcode is confirmed on opening."""
    out: dict = {}
    if Path(path).exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                out.setdefault((r["patient_id"], r["description"].split()[-1]), []).append(r["url"])
    return out


def read_slide(rec: dict, n_patches: int = 256, seed: int = 0, manifest: dict | None = None):
    """Return (patches uint8 NxPxPx3, level-0 xy coords, overview image, info)."""
    f = RangeFile(f"{GDC}/data/{rec['file_id']}", rec["file_size"], block=1 << 20)
    src = None
    try:
        with tifffile.TiffFile(f) as tif:
            base = tif.pages[0]
            mpp = slide_mpp(base.description)
            k = max(1, round(TARGET_MPP / mpp))  # 40x slides: average 2x2 pixels to reach 20x
            levels = [p for p in tif.pages if p.is_tiled]
            small = min(levels, key=lambda p: p.imagewidth)
            used = [(o, n) for o, n in zip(small.dataoffsets, small.databytecounts) if n]
            lo, hi = min(o for o, _ in used), max(o + n for o, n in used)
            if hi - lo < 2 * sum(n for _, n in used) + 65536:
                f.prefetch(lo, hi)
            overview = np.asarray(small.asarray())[..., :3]
            ds = base.imagewidth / small.imagewidth
            mask = tissue_mask(overview)

            tw, th = base.tilewidth, base.tilelength
            nc, nr = base.imagewidth // (tw * k), base.imagelength // (th * k)
            frac = tissue_fraction(mask, nr, nc, th * k / ds, tw * k / ds)
            rng = np.random.default_rng([seed, zlib.crc32(rec["slide_id"].encode())])
            patches, coords = [], []
            runs = sample_runs(frac, n_patches, rng)
            urls = (manifest or {}).get((rec["patient_id"], rec["slide_id"].rsplit("-", 1)[1]))
            try:
                src = MirrorTiles(urls, rec["slide_id"], base) if urls else GdcTiles(f, base)
            except (ValueError, AttributeError, struct.error):
                src = GdcTiles(f, base)

            def read_run(run):
                r, c, keep = run
                a, b = np.flatnonzero(keep)[[0, -1]]
                strip = np.full((th * k, len(keep) * tw * k, 3), 255, np.uint8)
                for i in range(k):
                    strip[i * th : (i + 1) * th, a * tw * k : (b + 1) * tw * k] = _read_tiles(
                        src, base, r * k + i, (c + a) * k, (c + b + 1) * k)
                return strip

            with ThreadPoolExecutor(REQUESTS) as ex:
                try:
                    strips = list(ex.map(read_run, runs))
                except ValueError:
                    if src.name == "gdc":
                        raise
                    src = GdcTiles(f, base)
                    strips = list(ex.map(read_run, runs))
            for (r, c, keep), strip in zip(runs, strips):
                for j in np.flatnonzero(keep):
                    a = strip[:, j * tw * k : (j + 1) * tw * k]
                    im = Image.fromarray(a).resize((PATCH, PATCH), Image.Resampling.BOX if k > 1
                                                   else Image.Resampling.BICUBIC)
                    patches.append(np.asarray(im))
                    coords.append(((c + j) * tw * k, r * th * k))
            if len(patches) < 16:
                raise ValueError(f"only {len(patches)} tissue patches found")
            info = {"mpp": mpp, "downsample": k, "tissue_patches": int((frac >= 0.5).sum()),
                    "source": src.name,
                    "mb": (f.fetched + (src.f.fetched if src.f is not f else 0)) / 1e6, "overview_ds": ds}
            return (np.stack(patches)[:n_patches], np.array(coords, np.int32)[:n_patches], overview, info)
    finally:
        f.close()
        if src is not None and src.f is not f:
            src.f.close()


class Encoder:
    def __init__(self, name: str = ENCODER):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=self.dtype).to(self.dev).eval()
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)

    def __call__(self, patches: np.ndarray, batch: int = 64) -> np.ndarray:
        t, out = self.torch, []
        with t.inference_mode():
            for i in range(0, len(patches), batch):
                x = t.from_numpy(patches[i : i + batch]).to(self.dev).permute(0, 3, 1, 2).float() / 255
                h = self.model(((x - self.mean) / self.std).to(self.dtype)).last_hidden_state[:, 0]
                out.append(h.float().cpu().numpy())
        return np.concatenate(out)


def extract(slides, data: Path, workers: int = 3, limit_seconds: float | None = None) -> dict:
    """Encode every slide not already done. Safe to stop and rerun; failures are logged."""
    imagecodecs.jpeg8_decode, imagecodecs.jpeg2k_decode  # noqa: B018 - load now, so a blocked DLL fails early
    fdir, odir = data / "features", data / "overviews"
    fdir.mkdir(parents=True, exist_ok=True)
    odir.mkdir(exist_ok=True)
    todo = [r for r in slides.to_dict("records") if not (fdir / f"{r['slide_id']}.npz").exists()]
    manifest = load_manifest(data / "raw" / "idc_slides.csv")
    enc, t0, done, failed, mb = Encoder(), time.time(), 0, {}, 0.0
    print(f"{len(slides) - len(todo)} done, {len(todo)} to do, encoder on {enc.dev}", flush=True)
    queue = iter(todo)
    with ThreadPoolExecutor(workers) as ex:
        live = {}

        def submit():
            if limit_seconds and time.time() - t0 > limit_seconds:
                return
            rec = next(queue, None)
            if rec:
                live[ex.submit(read_slide, rec, manifest=manifest)] = rec

        for _ in range(workers + 1):  # bounded, so decoded patches never pile up in memory
            submit()
        while live:
            fut = next(as_completed(list(live)))
            rec = live.pop(fut)
            submit()
            sid = rec["slide_id"]
            try:
                patches, coords, overview, info = fut.result()
                feats = enc(patches)
                if not np.isfinite(feats).all():
                    raise ValueError("non-finite features")
                im = Image.fromarray(overview)
                im.thumbnail((1024, 1024))
                im.save(odir / f"{sid}.jpg", quality=80)
                tmp = fdir / f"{sid}.tmp.npz"
                np.savez(tmp, features=feats.astype(np.float16), coords=coords, **info)
                tmp.replace(fdir / f"{sid}.npz")
                done, mb = done + 1, mb + info["mb"]
                if done % 10 == 0 or limit_seconds:
                    print(f"{done}/{len(todo)} {sid} n={len(feats)} {info['source']} {mb:.0f} MB "
                          f"{(time.time() - t0) / done:.1f} s/slide", flush=True)
            except Exception as e:  # noqa: BLE001 - one bad slide must not stop a long run
                failed[sid] = repr(e)
                print(f"FAILED {sid}: {e!r}", flush=True)
    return {"done": done, "failed": failed, "mb": mb, "seconds": time.time() - t0}
