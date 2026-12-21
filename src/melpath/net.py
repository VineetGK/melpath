"""HTTP helpers: retrying sessions, cached JSON calls and a range-request file object."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import requests

RETRY_STATUS = {429, 500, 502, 503, 504}


def request(method: str, url: str, session=None, tries: int = 6, timeout: int = 90, **kw):
    """Send a request, backing off on dropped connections and transient server errors."""
    s = session or requests
    for attempt in range(tries):
        try:
            r = s.request(method, url, timeout=timeout, **kw)
            if r.status_code not in RETRY_STATUS:
                r.raise_for_status()
                return r
            err: Exception = requests.HTTPError(f"{r.status_code} for {url}")
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            err = e
        if attempt < tries - 1:
            time.sleep(min(2**attempt, 20))
    raise err


def cached_json(path: Path, method: str, url: str, **kw):
    """Return JSON from `path` if present, else fetch and store it (raw data is never edited)."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = request(method, url, **kw).json()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)
    return data


class RangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file, fetched in cached blocks.

    Lets tifffile open a multi-GB slide while transferring only the bytes it touches.
    """

    def __init__(self, url: str, size: int, block: int = 1 << 18):
        self.url, self.size, self.block = url, int(size), block
        self.pos, self.fetched = 0, 0
        self.cache: dict[int, bytes] = {}
        self.session = requests.Session()
        self.session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def fetch(self, start: int, stop: int) -> bytes:
        stop = min(stop, self.size)
        r = request("GET", self.url, self.session, headers={"Range": f"bytes={start}-{stop - 1}"})
        if r.status_code != 206 or len(r.content) != stop - start:
            raise OSError(f"bad range response {r.status_code}, {len(r.content)} bytes")
        self.fetched += len(r.content)
        return r.content

    def prefetch(self, start: int, stop: int) -> None:
        """Load a byte span into the block cache with one request instead of one per block."""
        first, last = start // self.block, (stop - 1) // self.block
        if all(k in self.cache for k in range(first, last + 1)):
            return
        data = self.fetch(first * self.block, (last + 1) * self.block)
        for k in range(first, last + 1):
            i = (k - first) * self.block
            self.cache[k] = data[i : i + self.block]

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            k = self.pos // self.block
            if k not in self.cache:
                self.cache[k] = self.fetch(k * self.block, (k + 1) * self.block)
            off = self.pos - k * self.block
            chunk = self.cache[k][off : off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)

    def close(self):
        self.session.close()
        self.cache.clear()
        super().close()
