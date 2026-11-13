# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEP8 = 40
N = 4
THRESHOLD = 0.97
C1 = 0x9E3779B97F4A7C15
C8 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1

DICT_LOW = 0.12
DICT_CAP = 22000
D8_LOW = 0.03
D8_HIGH = 0.90
D8_CAP = 8000


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def h8_of(text: bytes) -> np.ndarray:
    c = codes_n(text, 8)
    return ((c * np.uint64(C8)) >> np.uint64(32)).astype(np.uint32)


def train(partitions) -> bytes:
    sampled = []
    s8 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_n(text, 4)).astype(np.uint32))
        if i % STEP8 == 0:
            s8.append(np.unique(h8_of(text)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    s = len(sampled)
    stopm = counts >= math.ceil(THRESHOLD * s)
    dm = (~stopm) & (counts >= math.ceil(DICT_LOW * s))
    dg, dc = grams[dm], counts[dm]
    if len(dg) > DICT_CAP:
        order = np.argsort(-dc, kind="stable")[:DICT_CAP]
        dg = np.sort(dg[order])
    stop = grams[stopm]
    del sampled
    h, hc = np.unique(np.concatenate(s8), return_counts=True)
    n8 = len(s8)
    m = (hc >= max(2, math.ceil(D8_LOW * n8))) & (hc <= D8_HIGH * n8)
    h, hc = h[m], hc[m]
    if len(h) > D8_CAP:
        order = np.argsort(-hc, kind="stable")[:D8_CAP]
        h = np.sort(h[order])
    return (np.array([len(stop), len(dg), len(h)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes()
            + h.astype("<u4").tobytes())


def _parse(shared):
    if not shared:
        z = np.zeros(0, np.uint64)
        return z, z, z
    ns, nd, n8 = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    arr = np.frombuffer(shared[12:], dtype="<u4").astype(np.uint64)
    return arr[:ns], arr[ns:ns + nd], arr[ns + nd:ns + nd + n8]


def _sizes(shared, nd, n8):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmb = (nd + 7) // 8
    b8 = (n8 + 7) // 8
    return bmb, b8, (total - bmb - b8 - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, dg, d8 = _parse(shared)
    bmb, b8, size = _sizes(shared, len(dg), len(d8))
    codes = np.unique(codes_n(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    bm = np.zeros(bmb * 8, dtype=bool)
    if len(dg) and len(codes):
        at = np.minimum(np.searchsorted(dg, codes), len(dg) - 1)
        hit = dg[at] == codes
        bm[at[hit]] = True
        codes = codes[~hit]
    bm8 = np.zeros(b8 * 8, dtype=bool)
    if len(d8):
        hs = np.unique(h8_of(text)).astype(np.uint64)
        if len(hs):
            at = np.minimum(np.searchsorted(d8, hs), len(d8) - 1)
            hit = d8[at] == hs
            bm8[at[hit]] = True
    bits = np.zeros(size, dtype=bool)
    k = 1
    if len(codes):
        k = int(max(1, min(3, round(0.693 * size / len(codes)))))
        for j in range(k):
            hv = (codes * np.uint64(C1)) ^ (codes * np.uint64(C8)) * np.uint64(j)
            positions = (hv >> np.uint64(32)) % np.uint64(size)
            bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(bm, bitorder="little").tobytes()
            + np.packbits(bm8, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, dg, d8 = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(dg.tolist())},
                          {c: i for i, c in enumerate(d8.tolist())},
                          _sizes(shared, len(dg), len(d8)))
    stop, dmap, d8map, (bmb, b8, size) = _CACHE[shared]
    k = summary[0]
    summary = memoryview(summary)[1:]
    for i in range(len(query) - 7):
        code = int.from_bytes(query[i:i + 8], "little")
        h = ((code * C8) & M64) >> 32
        idx = d8map.get(h)
        if idx is not None:
            if not (summary[bmb + (idx >> 3)] >> (idx & 7)) & 1:
                return False
    off = bmb + b8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        a = (code * C1) & M64
        b = (code * C8) & M64
        for j in range(k):
            position = (((a ^ ((b * j) & M64)) & M64) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END