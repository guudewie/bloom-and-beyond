# EVOLVE-BLOCK-START
import math
import struct

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEP8 = 20
STOP_FRAC = 0.99
M4 = 20000
M8 = 6000
MIN8 = 0.05
MAX8 = 0.90
MUL = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _sel8(codes):
    return ((codes * np.uint64(MUL)) >> np.uint64(60)) & np.uint64(3) == 0


def train(partitions) -> bytes:
    s4, s8 = [], []
    n8s = 0
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(t, 4)))
        if i % STEP8 == 0:
            c = np.unique(codes_of(t, 8))
            s8.append(c[_sel8(c)])
            n8s += 1
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    thr = math.ceil(STOP_FRAC * len(s4))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:M4]
    exact = np.sort(g2[order])
    del s4, grams, counts
    g8, c8 = np.unique(np.concatenate(s8), return_counts=True)
    del s8
    keep = (c8 >= max(2, math.ceil(MIN8 * n8s))) & (c8 <= MAX8 * n8s)
    g8, c8 = g8[keep], c8[keep]
    o8 = np.argsort(-c8, kind="stable")[:M8]
    ex8 = np.sort(g8[o8])
    return (struct.pack("<III", len(stop), len(exact), len(ex8))
            + stop.astype("<u4").tobytes() + exact.astype("<u4").tobytes()
            + ex8.astype("<u8").tobytes())


def _parse(shared):
    ns, ne, n8 = struct.unpack_from("<III", shared, 0)
    off = 12
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=off).astype(np.uint64)
    off += 4 * ns
    exact = np.frombuffer(shared, dtype="<u4", count=ne, offset=off).astype(np.uint64)
    off += 4 * ne
    ex8 = np.frombuffer(shared, dtype="<u8", count=n8, offset=off).astype(np.uint64)
    return stop, exact, ex8


def _sizes(shared, ne, n8):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    eb = (ne + 7) // 8
    e8 = (n8 + 7) // 8
    return eb, e8, (total - eb - e8) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact, ex8 = _parse(shared)
    eb, e8, bsize = _sizes(shared, len(exact), len(ex8))
    codes = np.unique(codes_of(text, 4))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    ine, at = _member(exact, codes)
    ebits = np.zeros(eb * 8, dtype=bool)
    ebits[at[ine]] = True
    c8 = np.unique(codes_of(text, 8))
    in8, at8 = _member(ex8, c8)
    bits8 = np.zeros(e8 * 8, dtype=bool)
    bits8[at8[in8]] = True
    rest = codes[~ine]
    bbits = np.zeros(bsize, dtype=bool)
    pos = ((rest * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(bsize)
    bbits[pos.astype(np.int64)] = True
    return (np.packbits(ebits, bitorder="little").tobytes()
            + np.packbits(bits8, bitorder="little").tobytes()
            + np.packbits(bbits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, exact, ex8 = _parse(shared)
        eb, e8, bsize = _sizes(shared, len(exact), len(ex8))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(exact.tolist())},
             {g: i for i, g in enumerate(ex8.tolist())}, eb, e8, bsize)
        _CACHE[shared] = c
    stop, idx, idx8, eb, e8, bsize = c
    if idx8:
        off = eb * 8
        for i in range(len(query) - 7):
            j = idx8.get(int.from_bytes(query[i:i + 8], "little"))
            if j is not None:
                j += off
                if not (summary[j >> 3] >> (j & 7)) & 1:
                    return False
    base = eb + e8
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = idx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        else:
            p = (((code * MUL) & M64) >> 32) % bsize
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END
