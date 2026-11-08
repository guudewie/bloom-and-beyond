# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
DICT_CAP = 24000
C1 = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


class Layout:
    """Geometry of a partition summary, derived from the shared bytes."""

    def __init__(self, shared: bytes):
        if shared:
            arr = np.frombuffer(shared, dtype="<u4")
            ns = int(arr[0])
            self.stop = arr[1:1 + ns].astype(np.uint64)
            self.dict = arr[1 + ns:].astype(np.uint64)
        else:
            self.stop = np.zeros(0, np.uint64)
            self.dict = np.zeros(0, np.uint64)
        self.total_bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        self.nd = len(self.dict)
        self.nb = self.total_bits - self.nd
        self._stopset = None
        self._dmap = None

    # ---- vectorised side (build) ----
    def positions(self, codes: np.ndarray) -> np.ndarray:
        codes = np.unique(codes)
        if len(self.stop) and len(codes):
            at = np.minimum(np.searchsorted(self.stop, codes), len(self.stop) - 1)
            codes = codes[self.stop[at] != codes]
        out = []
        if self.nd and len(codes):
            at = np.minimum(np.searchsorted(self.dict, codes), self.nd - 1)
            hit = self.dict[at] == codes
            out.append(at[hit].astype(np.int64))
            codes = codes[~hit]
        if len(codes):
            pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(self.nb)
            out.append(pos.astype(np.int64) + self.nd)
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    # ---- scalar side (query) ----
    def prepare_scalar(self):
        if self._stopset is None:
            self._stopset = frozenset(self.stop.tolist())
            self._dmap = {v: i for i, v in enumerate(self.dict.tolist())}

    def position(self, code: int):
        if code in self._stopset:
            return None
        idx = self._dmap.get(code)
        if idx is not None:
            return idx
        return self.nd + ((((code * C1) & 0xFFFFFFFFFFFFFFFF) >> 32) % self.nb)


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    lim = math.ceil(THRESHOLD * len(sampled))
    stop = grams[counts >= lim]
    rest = grams[counts < lim]
    rc = counts[counts < lim]
    order = np.argsort(-rc, kind="stable")[:DICT_CAP]
    d = np.sort(rest[order])
    out = np.concatenate([np.array([len(stop)], np.uint64), stop, d]).astype("<u4")
    return out.tobytes()


def build(text: bytes, shared: bytes = b"") -> bytes:
    lay = Layout(shared)
    bits = np.zeros(lay.total_bits, dtype=bool)
    pos = lay.positions(codes_of(text))
    if len(pos):
        bits[pos] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    lay = _CACHE.get(shared)
    if lay is None:
        lay = Layout(shared)
        lay.prepare_scalar()
        _CACHE[shared] = lay
    for i in range(len(query) - N + 1):
        p = lay.position(int.from_bytes(query[i:i + N], "little"))
        if p is None:
            continue
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
