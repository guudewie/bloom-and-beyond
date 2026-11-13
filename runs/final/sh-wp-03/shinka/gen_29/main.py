# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C = 0x9E3779B97F4A7C15
MID_CAP = 18000
MID_LOW = 0.25
GAPS = (4, 2)
CAPS = (9000, 5000)
LOWP = 0.12
PRE = 100


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _pairs(c4, freq, d):
    if len(c4) <= d:
        return np.zeros(0, dtype=np.uint64)
    f = np.isin(c4, freq)
    v = f[:-d] & f[d:]
    c = c4[:-d] | (c4[d:] << np.uint64(32))
    return np.unique(c[v])


def _allpairs(c4, d):
    if len(c4) <= d:
        return np.zeros(0, dtype=np.uint64)
    return np.unique(c4[:-d] | (c4[d:] << np.uint64(32)))


def train(partitions) -> bytes:
    sampled = []
    pre = []
    sp = [[] for _ in GAPS]
    freq = None

    def mkfreq():
        g, c = np.unique(np.concatenate(sampled), return_counts=True)
        return np.sort(g[c >= 0.6 * LOWP * len(sampled)])

    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        c4 = codes_of(t)
        sampled.append(np.unique(c4))
        if freq is None:
            pre.append(c4)
            if len(pre) >= PRE:
                freq = mkfreq()
                for x in pre:
                    for k, d in enumerate(GAPS):
                        sp[k].append(_pairs(x, freq, d))
                pre = []
        else:
            for k, d in enumerate(GAPS):
                sp[k].append(_pairs(c4, freq, d))
    if freq is None:
        freq = mkfreq()
        for x in pre:
            for k, d in enumerate(GAPS):
                sp[k].append(_pairs(x, freq, d))
    n = len(sampled)
    lists = []
    for k in range(len(GAPS)):
        g, c = np.unique(np.concatenate(sp[k]), return_counts=True)
        s = (c >= LOWP * n) & (c < 0.95 * n)
        g, c = g[s], c[s]
        o = np.argsort(-c, kind="stable")[:CAPS[k]]
        b = np.sort(g[o])
        lists.append(b[:(len(b) // 8) * 8])
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi])
    sel = (counts < hi) & (counts >= MID_LOW * n)
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = np.sort(mg[order])
    mid = mid[:(len(mid) // 8) * 8]
    head = np.array([len(stop), len(mid)] + [len(b) for b in lists], dtype="<u4").tobytes()
    out = head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()
    for b in lists:
        out += b.astype("<u8").tobytes()
    return out


def _parse(shared):
    h = [int(x) for x in np.frombuffer(shared[:8 + 4 * len(GAPS)], dtype="<u4")]
    o = 8 + 4 * len(GAPS)
    stop = np.frombuffer(shared[o:o + 4 * h[0]], dtype="<u4").astype(np.uint64)
    o += 4 * h[0]
    mid = np.frombuffer(shared[o:o + 4 * h[1]], dtype="<u4").astype(np.uint64)
    o += 4 * h[1]
    lists = []
    for k in range(len(GAPS)):
        nb = h[2 + k]
        lists.append(np.frombuffer(shared[o:o + 8 * nb], dtype="<u8").astype(np.uint64))
        o += 8 * nb
    return stop, mid, lists


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, lists = _parse(shared)
    pre = len(mid) // 8 + sum(len(b) // 8 for b in lists)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - pre) * 8
    c4 = codes_of(text)
    out = b""
    codes = np.unique(c4)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits = np.zeros(len(mid), dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        midbits[at[hit]] = True
        codes = codes[~hit]
    out += np.packbits(midbits, bitorder="little").tobytes()
    for k, d in enumerate(GAPS):
        b = lists[k]
        bb = np.zeros(len(b), dtype=bool)
        cp = _allpairs(c4, d)
        if len(b) and len(cp):
            at = np.minimum(np.searchsorted(b, cp), len(b) - 1)
            hit = b[at] == cp
            bb[at[hit]] = True
        out += np.packbits(bb, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return out + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, mid, lists = _parse(shared)
        offs = []
        o = len(mid) // 8
        dicts = []
        for b in lists:
            dicts.append(({c: i for i, c in enumerate(b.tolist())}, o))
            o += len(b) // 8
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(mid.tolist())}, dicts, o)
    stop, mid, dicts, off = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - off) * 8
    L = len(query)
    if L < N:
        return True
    g = [int.from_bytes(query[i:i + N], "little") for i in range(L - N + 1)]
    for k, d in enumerate(GAPS):
        dic, o = dicts[k]
        if not dic:
            continue
        for i in range(len(g) - d):
            j = dic.get(g[i] | (g[i + d] << 32))
            if j is not None and not (summary[o + (j >> 3)] >> (j & 7)) & 1:
                return False
    M = 1 << 64
    for code in g:
        if code in stop:
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C) % M) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END