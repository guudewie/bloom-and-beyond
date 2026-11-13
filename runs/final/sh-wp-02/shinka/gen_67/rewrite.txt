# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
MID_MIN = 0.08
MID_CAP = 26000
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(MID_MIN * len(sampled))
    stop = grams[counts >= hi]
    sel = (counts < hi) & (counts >= lo)
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MID_CAP:
        order = np.argsort(-mc, kind="stable")[:MID_CAP]
        mg = np.sort(mg[order])
    return (np.array([len(stop)], dtype="<u4").tobytes() + stop.astype("<u4").tobytes()
            + mg.astype("<u4").tobytes())


def split_shared(shared):
    if not shared:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64)
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def _layout(shared, nmid):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mbytes = (nmid + 7) // 8
    return mbytes, (total - mbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = split_shared(shared)
    mbytes, size = _layout(shared, len(mid))
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(mbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    st = _CACHE.get(shared)
    if st is None:
        s, m = split_shared(shared)
        mbytes, size = _layout(shared, len(m))
        st = (frozenset(s.tolist()), {c: i for i, c in enumerate(m.tolist())}, mbytes, size)
        _CACHE[shared] = st
    stop, midmap, mbytes, size = st
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in seen or code in stop:
            continue
        seen.add(code)
        idx = midmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[mbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END