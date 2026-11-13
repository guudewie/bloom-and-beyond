# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)
LOW = 0.25
DMAX = 22000
D5 = 3500
D6 = 2500
LOW5 = 0.25


def codes_n(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes_of(data):
    return codes_n(data, N)


def _merge(g, c, ng, nc):
    ag = np.concatenate([g, ng]); ac = np.concatenate([c, nc])
    u, inv = np.unique(ag, return_inverse=True)
    s = np.zeros(len(u), dtype=np.int64)
    np.add.at(s, inv, ac)
    return u, s


def train(partitions) -> bytes:
    sampled = []
    g5 = np.zeros(0, np.uint64); c5 = np.zeros(0, np.int64)
    buf5 = []
    g6 = np.zeros(0, np.uint64); c6 = np.zeros(0, np.int64)
    buf6 = []
    ns = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        ns += 1
        sampled.append(np.unique(codes_of(text)))
        buf5.append(np.unique(codes_n(text, 5)))
        buf6.append(np.unique(codes_n(text, 6)))
        if len(buf6) >= 50:
            u, cc = np.unique(np.concatenate(buf6), return_counts=True)
            keep = cc >= 3
            g6, c6 = _merge(g6, c6, u[keep], cc[keep].astype(np.int64))
            buf6 = []
        if len(buf5) >= 50:
            u, cc = np.unique(np.concatenate(buf5), return_counts=True)
            keep = cc >= 3
            g5, c5 = _merge(g5, c5, u[keep], cc[keep].astype(np.int64))
            buf5 = []
    if buf5:
        u, cc = np.unique(np.concatenate(buf5), return_counts=True)
        keep = cc >= 2
        g5, c5 = _merge(g5, c5, u[keep], cc[keep].astype(np.int64))
    if buf6:
        u, cc = np.unique(np.concatenate(buf6), return_counts=True)
        keep = cc >= 2
        g6, c6 = _merge(g6, c6, u[keep], cc[keep].astype(np.int64))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * ns)
    stop = np.sort(grams[counts >= hi])
    mid = (counts < hi) & (counts >= math.ceil(LOW * ns))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    dic = np.sort(mg)
    m5 = (c5 < hi) & (c5 >= math.ceil(LOW5 * ns))
    fg, fc = g5[m5], c5[m5]
    order = np.argsort(np.abs(fc - 0.5 * ns), kind="stable")[:D5]
    m6 = (c6 < hi) & (c6 >= math.ceil(LOW5 * ns))
    hg, hc = g6[m6], c6[m6]
    o6 = np.argsort(np.abs(hc - 0.5 * ns), kind="stable")[:D6]
    d5 = np.sort(np.concatenate([fg[order], hg[o6]]))
    return (np.array([len(stop), len(dic), len(d5)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()
            + d5.astype("<u8").tobytes())


def _parse(shared):
    e = np.zeros(0, dtype=np.uint64)
    if not shared:
        return e, e, e
    a, b, c = np.frombuffer(shared[:12], dtype="<u4").tolist()
    o = 12
    s = np.frombuffer(shared[o:o + 4 * a], dtype="<u4").astype(np.uint64); o += 4 * a
    d = np.frombuffer(shared[o:o + 4 * b], dtype="<u4").astype(np.uint64); o += 4 * b
    f = np.frombuffer(shared[o:o + 8 * c], dtype="<u8").astype(np.uint64)
    return s, d, f


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), None
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic, d5 = _parse(shared)
    dbytes = (len(dic) + 7) // 8
    fbytes = (len(d5) + 7) // 8
    size = (total - 1 - dbytes - fbytes) * 8
    codes = np.unique(codes_of(text))
    m, _ = _member(stop, codes)
    codes = codes[~m]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    m, at = _member(dic, codes)
    if at is not None:
        dbits[at[m].astype(np.int64)] = True
    codes = codes[~m]
    fbits = np.zeros(fbytes * 8, dtype=bool)
    c5 = np.unique(np.concatenate([codes_n(text, 5), codes_n(text, 6)]))
    m5, at5 = _member(d5, c5)
    if at5 is not None:
        fbits[at5[m5].astype(np.int64)] = True
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(max(1, min(4, round(0.693 * size / n))))
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d, f = _parse(shared)
        dbytes = (len(d) + 7) // 8
        fbytes = (len(f) + 7) // 8
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {g: i for i, g in enumerate(d.tolist())},
                          {g: i for i, g in enumerate(f.tolist())},
                          dbytes, fbytes, (total - 1 - dbytes - fbytes) * 8)
    stop, dic, d5, dbytes, fbytes, size = _CACHE[shared]
    k = summary[0]
    summary = memoryview(summary)[1:]
    if d5:
        for i in range(len(query) - 4):
            j = d5.get(int.from_bytes(query[i:i + 5], "little"))
            if j is not None:
                j += dbytes * 8
                if not (summary[j >> 3] >> (j & 7)) & 1:
                    return False
        for i in range(len(query) - 5):
            j = d5.get(int.from_bytes(query[i:i + 6], "little"))
            if j is not None:
                j += dbytes * 8
                if not (summary[j >> 3] >> (j & 7)) & 1:
                    return False
    off = dbytes + fbytes
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in ALLC[:k]:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END