# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.15
MAXF = 20000
C2 = 0xA0761D6478BD642F
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = counts >= math.ceil(0.92 * len(sampled))
    sl = np.sort(grams[hi])
    keep = (counts >= math.ceil(THRESHOLD * len(sampled))) & ~hi
    g, c = grams[keep], counts[keep]
    if len(g) > MAXF:
        g = g[np.argsort(-c, kind="stable")[:MAXF]]
    return (np.array([len(sl)], dtype="<u4").tobytes() + sl.astype("<u4").tobytes()
            + np.sort(g).astype("<u4").tobytes())


def _split(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    a = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    k = int(a[0])
    return a[1:1 + k], a[1 + k:]


def build(text: bytes, shared: bytes) -> bytes:
    sl, stop = _split(shared)
    m = len(stop)
    eb = (m + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb) * 8
    codes = codes_of(text)
    if len(sl) and len(codes):
        at = np.minimum(np.searchsorted(sl, codes), len(sl) - 1)
        codes = codes[sl[at] != codes]
    exact = np.zeros(eb * 8, dtype=bool)
    if m and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), m - 1)
        hit = stop[at] == codes
        exact[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    allc = codes_of(text)
    if len(allc) > 4:
        pk = np.unique((allc[:-4] << np.uint64(32)) | allc[4:])
        h = pk * np.uint64(0xD6E8FEB86659FD93)
        pk = h[(h >> np.uint64(59)) == np.uint64(0)]
        pos = ((pk * np.uint64(C2)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        sl, ex = _split(shared)
        _STOP_SETS[shared] = ({c: i for i, c in enumerate(ex.tolist())}, frozenset(sl.tolist()))
    stop, sls = _STOP_SETS[shared]
    eb = (len(stop) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb) * 8
    M = 1 << 64
    for i in range(len(query) - 7):
        pk = (int.from_bytes(query[i + 4:i + 8], "little") << 32) | int.from_bytes(query[i:i + 4], "little")
        h = (pk * 0xD6E8FEB86659FD93) % M
        if (h >> 59) == 0:
            position = (((h * C2) % M) >> 32) % size
            if not (summary[eb + (position >> 3)] >> (position & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in sls:
            continue
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[eb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END