# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.97
DICT_LOW = 0.1
CAP4 = 24000
CAP6 = 5000
LOW6 = 2.0
HIGH6 = 0.85
CAND_PARTS = 30
CONST = 0x9E3779B97F4A7C15
C8 = 0xC2B2AE3D27D4EB4F
MASK = (1 << 64) - 1
STEP8 = 40
D8_LOW = 0.03
D8_HIGH = 0.90
D8_CAP = 6000


def h8_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 7, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(8):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(C8)) >> np.uint64(32)).astype(np.uint32)


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def train(partitions) -> bytes:
    s4 = []
    cand_lists = []
    cand = None
    cand_counts = None
    s = 0
    s8 = []
    for i, text in enumerate(partitions):
        if i % STEP8 == 0:
            s8.append(np.unique(h8_of(text)))
        if i % STEP:
            continue
        s += 1
        s4.append(np.unique(codes_of(text, 4)).astype(np.uint32))
        u6 = np.unique(codes_of(text, 6))
        if s <= CAND_PARTS:
            cand_lists.append(u6)
            if s == CAND_PARTS:
                g, c = np.unique(np.concatenate(cand_lists), return_counts=True)
                cand = g[c >= max(2, int(LOW6 * CAND_PARTS * 0.6))]
                cand_counts = np.zeros(len(cand), np.int64)
                for u in cand_lists:
                    hit, at = _member(cand, u)
                    cand_counts[at[hit]] += 1
                cand_lists = None
        else:
            hit, at = _member(cand, u6)
            cand_counts[at[hit]] += 1
    if cand is None and cand_lists:
        g, c = np.unique(np.concatenate(cand_lists), return_counts=True)
        cand, cand_counts = g, c
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    stopm = counts >= math.ceil(THRESHOLD * s)
    dm = (~stopm) & (counts >= math.ceil(DICT_LOW * s))
    dg, dc = grams[dm], counts[dm]
    if len(dg) > CAP4:
        dg = np.sort(dg[np.argsort(-dc, kind="stable")[:CAP4]])
    stop = grams[stopm]
    if cand is None:
        d6 = np.zeros(0, np.uint64)
    else:
        m = (cand_counts >= LOW6 * s) & (cand_counts <= HIGH6 * s)
        c6, cc = cand[m], cand_counts[m]
        # prefer near 50% frequency (most informative)
        if len(c6) > CAP6:
            score = np.abs(cc / s - 0.5)
            c6 = c6[np.argsort(score, kind="stable")[:CAP6]]
        d6 = np.sort(c6).astype(np.uint64)
    if s8:
        h, hc = np.unique(np.concatenate(s8), return_counts=True)
        n8 = len(s8)
        m = (hc >= max(2, math.ceil(D8_LOW * n8))) & (hc <= D8_HIGH * n8)
        h, hc = h[m], hc[m]
        if len(h) > D8_CAP:
            h = np.sort(h[np.argsort(-hc, kind="stable")[:D8_CAP]])
    else:
        h = np.zeros(0, np.uint32)
    head = np.array([len(stop), len(dg), len(d6), len(h)], dtype="<u4").tobytes()
    return (head + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes()
            + d6.astype("<u8").tobytes() + h.astype("<u4").tobytes())


def _parse(shared):
    if not shared:
        z = np.zeros(0, np.uint64)
        return z, z, z, z
    ns, n4, n6, n8 = (int(x) for x in np.frombuffer(shared[:16], dtype="<u4"))
    o = 16
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64); o += 4 * ns
    d4 = np.frombuffer(shared[o:o + 4 * n4], dtype="<u4").astype(np.uint64); o += 4 * n4
    d6 = np.frombuffer(shared[o:o + 8 * n6], dtype="<u8").astype(np.uint64); o += 8 * n6
    d8 = np.frombuffer(shared[o:o + 4 * n8], dtype="<u4").astype(np.uint64)
    return stop, d4, d6, d8


def _sizes(shared, nbits):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmb = (nbits + 7) // 8
    return bmb, (total - bmb) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, d4, d6, d8 = _parse(shared)
    bmb, size = _sizes(shared, len(d4) + len(d6) + len(d8))
    codes = np.unique(codes_of(text, 4))
    hit, _ = _member(stop, codes)
    codes = codes[~hit]
    bm = np.zeros(bmb * 8, dtype=bool)
    hit, at = _member(d4, codes)
    bm[at[hit]] = True
    codes = codes[~hit]
    if len(d6):
        c6 = np.unique(codes_of(text, 6))
        h6, a6 = _member(d6, c6)
        bm[len(d4) + a6[h6]] = True
    if len(d8):
        hs = np.unique(h8_of(text)).astype(np.uint64)
        k8, a8 = _member(d8, hs)
        bm[len(d4) + len(d6) + a8[k8]] = True
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(bm, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, d4, d6, d8 = _parse(shared)
        n4 = len(d4)
        n46 = n4 + len(d6)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(d4.tolist())},
                          {c: i + n4 for i, c in enumerate(d6.tolist())},
                          _sizes(shared, n46 + len(d8)),
                          {c: i + n46 for i, c in enumerate(d8.tolist())})
    stop, m4, m6, (bmb, size), m8 = _CACHE[shared]
    L = len(query)
    if m8:
        for i in range(L - 7):
            code = int.from_bytes(query[i:i + 8], "little")
            idx = m8.get(((code * C8) & MASK) >> 32)
            if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    if m6:
        for i in range(L - 5):
            idx = m6.get(int.from_bytes(query[i:i + 6], "little"))
            if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        idx = m4.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[bmb + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END