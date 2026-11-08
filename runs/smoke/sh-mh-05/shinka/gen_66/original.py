# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
THRESHOLD = 0.95
DICT_CAP = 30000
C1 = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def parse(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    arr = np.frombuffer(shared, dtype="<u4")
    ns = int(arr[0])
    return arr[1:1 + ns].astype(np.uint64), arr[1 + ns:].astype(np.uint64)


def layout(shared, ndict):
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    return total - ndict


def train(partitions) -> bytes:
    acc = None
    nsamp = 0
    batch = []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        nsamp += 1
        batch.append(np.unique(codes_of(text)))
        if len(batch) >= 100:
            g, c = np.unique(np.concatenate(batch), return_counts=True)
            batch = []
            if acc is None:
                acc = (g, c)
            else:
                gg = np.concatenate([acc[0], g]); cc = np.concatenate([acc[1], c])
                u, inv = np.unique(gg, return_inverse=True)
                acc = (u, np.bincount(inv, weights=cc).astype(np.int64))
    if batch:
        g, c = np.unique(np.concatenate(batch), return_counts=True)
        if acc is None:
            acc = (g, c)
        else:
            gg = np.concatenate([acc[0], g]); cc = np.concatenate([acc[1], c])
            u, inv = np.unique(gg, return_inverse=True)
            acc = (u, np.bincount(inv, weights=cc).astype(np.int64))
    if acc is None:
        return b""
    grams, counts = acc
    lim = math.ceil(THRESHOLD * nsamp)
    stop = grams[counts >= lim]
    rest = grams[counts < lim]
    rc = counts[counts < lim]
    order = np.argsort(-rc, kind="stable")[:DICT_CAP]
    d = np.sort(rest[order])
    out = np.concatenate([np.array([len(stop)], np.uint64), stop, d]).astype("<u4")
    return out.tobytes()


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, d = parse(shared)
    nb = layout(shared, len(d))
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(len(d), dtype=bool)
    if len(d) and len(codes):
        at = np.minimum(np.searchsorted(d, codes), len(d) - 1)
        hit = d[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(nb, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(nb)
        bits[pos.astype(np.int64)] = True
    return np.packbits(np.concatenate([dbits, bits]), bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, d = parse(shared)
        c = (frozenset(stop.tolist()), {v: i for i, v in enumerate(d.tolist())},
             len(d), layout(shared, len(d)))
        _CACHE[shared] = c
    stop, dmap, nd, nb = c
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            p = idx
        else:
            p = nd + ((((code * C1) % (1 << 64)) >> 32) % nb)
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END