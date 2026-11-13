# EVOLVE-BLOCK-START
import math
import struct

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 6
STEP8 = 20
STOP_FRAC = 0.9
M4 = 22000
M8 = 4000
M6 = 4000
HI8 = 0.8
MUL = 0x9E3779B97F4A7C15


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(G, C, g, c):
    ag = np.concatenate([G, g])
    ac = np.concatenate([C, c])
    o = np.argsort(ag, kind="stable")
    ag, ac = ag[o], ac[o]
    if len(ag) == 0:
        return ag, ac
    starts = np.flatnonzero(np.concatenate([[True], ag[1:] != ag[:-1]]))
    return ag[starts], np.add.reduceat(ac, starts)


def train(partitions) -> bytes:
    s4 = []
    G8 = np.zeros(0, dtype=np.uint64)
    C8 = np.zeros(0, dtype=np.int64)
    batch = []
    n8 = 0
    G6 = np.zeros(0, dtype=np.uint64)
    C6 = np.zeros(0, dtype=np.int64)
    b6 = []
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_n(t, 4)))
        if i % STEP8 == 0:
            b6.append(np.unique(codes_n(t, 6)))
            if len(b6) >= 20:
                g, c = np.unique(np.concatenate(b6), return_counts=True)
                G6, C6 = _merge(G6, C6, g, c.astype(np.int64))
                b6 = []
                if len(G6) > 15_000_000:
                    k = C6 >= 2
                    G6, C6 = G6[k], C6[k]
            batch.append(np.unique(codes_n(t, 8)))
            n8 += 1
            if len(batch) >= 20:
                g, c = np.unique(np.concatenate(batch), return_counts=True)
                G8, C8 = _merge(G8, C8, g, c.astype(np.int64))
                batch = []
                if len(G8) > 15_000_000:
                    k = C8 >= 2
                    G8, C8 = G8[k], C8[k]
    if batch:
        g, c = np.unique(np.concatenate(batch), return_counts=True)
        G8, C8 = _merge(G8, C8, g, c.astype(np.int64))
    if b6:
        g, c = np.unique(np.concatenate(b6), return_counts=True)
        G6, C6 = _merge(G6, C6, g, c.astype(np.int64))
    k6 = C6 < HI8 * max(n8, 1)
    G6, C6 = G6[k6], C6[k6]
    ex6 = np.sort(G6[np.argsort(-C6, kind="stable")[:M6]])
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    thr = math.ceil(STOP_FRAC * len(s4))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    exact = np.sort(g2[np.argsort(-c2, kind="stable")[:M4]])
    k = C8 < HI8 * max(n8, 1)
    G8, C8 = G8[k], C8[k]
    ex8 = np.sort(G8[np.argsort(-C8, kind="stable")[:M8]])
    return (struct.pack("<IIII", len(stop), len(exact), len(ex8), len(ex6))
            + stop.astype("<u4").tobytes() + exact.astype("<u4").tobytes()
            + ex8.astype("<u8").tobytes() + ex6.astype("<u8").tobytes())


def _parse6(shared):
    ns, ne, n8, n6 = struct.unpack_from("<IIII", shared, 0)
    off = 16 + 4 * ns + 4 * ne + 8 * n8
    return np.frombuffer(shared, dtype="<u8", count=n6, offset=off).astype(np.uint64)


def _parse(shared):
    ns, ne, n8 = struct.unpack_from("<III", shared, 0)
    off = 16
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=off).astype(np.uint64)
    off += 4 * ns
    exact = np.frombuffer(shared, dtype="<u4", count=ne, offset=off).astype(np.uint64)
    off += 4 * ne
    ex8 = np.frombuffer(shared, dtype="<u8", count=n8, offset=off).astype(np.uint64)
    return stop, exact, ex8


def _sizes(shared, ne, n8):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    n6 = struct.unpack_from("<IIII", shared, 0)[3]
    eb = (ne + 7) // 8
    e8 = (n8 + 7) // 8 + (n6 + 7) // 8
    return eb, e8, (total - eb - e8) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact, ex8 = _parse(shared)
    eb, e8, bsize = _sizes(shared, len(exact), len(ex8))
    codes = np.unique(codes_n(text, 4))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    ine, at = _member(exact, codes)
    ebits = np.zeros(eb * 8, dtype=bool)
    ebits[at[ine]] = True
    c8 = np.unique(codes_n(text, 8))
    in8, at8 = _member(ex8, c8)
    bits8 = np.zeros(e8 * 8, dtype=bool)
    bits8[at8[in8]] = True
    ex6 = _parse6(shared)
    off6 = ((len(ex8) + 7) // 8) * 8
    c6 = np.unique(codes_n(text, 6))
    in6, at6 = _member(ex6, c6)
    bits8[off6 + at6[in6]] = True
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
        ex6 = _parse6(shared)
        off6 = ((len(ex8) + 7) // 8) * 8
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(exact.tolist())},
             {g: i for i, g in enumerate(ex8.tolist())}, eb, e8, bsize,
             {g: i + off6 for i, g in enumerate(ex6.tolist())})
        _CACHE[shared] = c
    stop, idx, idx8, eb, e8, bsize, idx6 = c
    for i in range(len(query) - 7):
        j = idx8.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None and not (summary[eb + (j >> 3)] >> (j & 7)) & 1:
            return False
    for i in range(len(query) - 5):
        j = idx6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[eb + (j >> 3)] >> (j & 7)) & 1:
            return False
    M64 = (1 << 64) - 1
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