# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.12
STOPT = 0.95
MAXF = 24000
M1 = 0xFF51AFD7ED558CCD
M2 = 0xC4CEB9FE1A85EC53
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _mix_np(c):
    c = c ^ (c >> np.uint64(33))
    c = c * np.uint64(M1)
    c = c ^ (c >> np.uint64(33))
    c = c * np.uint64(M2)
    c = c ^ (c >> np.uint64(33))
    return c


def _mix(c):
    c ^= c >> 33
    c = (c * M1) & MASK
    c ^= c >> 33
    c = (c * M2) & MASK
    c ^= c >> 33
    return c


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = counts >= math.ceil(STOPT * len(sampled))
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
    codes = np.unique(codes_of(text))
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
    if len(codes):
        positions = _mix_np(codes.astype(np.uint64)) % np.uint64(size)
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
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in sls:
            continue
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = _mix(code) % size
        if not (summary[eb + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END