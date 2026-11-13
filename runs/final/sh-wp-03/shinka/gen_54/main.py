# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.15
STOPT = 0.95
MAXF = 20000
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    acc = {}
    n = 0
    batch = []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        n += 1
        batch.append(np.unique(codes_of(text)))
        if len(batch) >= 100:
            g, c = np.unique(np.concatenate(batch), return_counts=True)
            batch = []
            acc_g = acc.get("g")
            if acc_g is None:
                acc["g"], acc["c"] = g, c
            else:
                ag = np.concatenate([acc_g, g]); ac = np.concatenate([acc["c"], c])
                ug, inv = np.unique(ag, return_inverse=True)
                uc = np.zeros(len(ug), np.int64); np.add.at(uc, inv, ac)
                acc["g"], acc["c"] = ug, uc
    if batch:
        g, c = np.unique(np.concatenate(batch), return_counts=True)
        if "g" in acc:
            ag = np.concatenate([acc["g"], g]); ac = np.concatenate([acc["c"], c])
            ug, inv = np.unique(ag, return_inverse=True)
            uc = np.zeros(len(ug), np.int64); np.add.at(uc, inv, ac)
            g, c = ug, uc
        acc["g"], acc["c"] = g, c
    grams, counts = acc["g"], acc["c"]
    hi = counts >= math.ceil(STOPT * n)
    sl = np.sort(grams[hi])
    keep = (counts >= math.ceil(THRESHOLD * n)) & ~hi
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
    positions = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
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
        position = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[eb + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END