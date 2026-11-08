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
C2 = 0xC2B2AE3D27D4EB4F
MASK = (1 << 64) - 1
FRAC8 = 0.2
SAMPLE = 16


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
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
    n8 = int(total * FRAC8)
    nb = total - ndict - n8
    return nb, n8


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


def build(text: bytes, shared: bytes) -> bytes:
    stop, d = parse(shared)
    nb, n8 = layout(shared, len(d))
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
    bits8 = np.zeros(n8, dtype=bool)
    c8 = np.unique(codes_of(text, 8))
    if len(c8):
        with np.errstate(over="ignore"):
            h = c8 * np.uint64(C2)
        h ^= h >> np.uint64(29)
        sel = (h & np.uint64(SAMPLE - 1)) == np.uint64(0)
        h = h[sel]
        if len(h):
            pos = (h >> np.uint64(32)) % np.uint64(n8)
            bits8[pos.astype(np.int64)] = True
    return np.packbits(np.concatenate([dbits, bits, bits8]), bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, d = parse(shared)
        nb, n8 = layout(shared, len(d))
        c = (frozenset(stop.tolist()), {v: i for i, v in enumerate(d.tolist())},
             len(d), nb, n8)
        _CACHE[shared] = c
    stop, dmap, nd, nb, n8 = c
    base8 = nd + nb
    for i in range(len(query) - 7):
        code = int.from_bytes(query[i:i + 8], "little")
        h = (code * C2) & MASK
        h ^= h >> 29
        if h & (SAMPLE - 1):
            continue
        p = base8 + ((h >> 32) % n8)
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            p = idx
        else:
            p = nd + ((((code * C1) & MASK) >> 32) % nb)
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END