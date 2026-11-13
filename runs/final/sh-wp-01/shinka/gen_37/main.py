# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 20
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
M = 30000
MB = M // 8
NS = (4, 5, 6, 7)


def codes_of(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def tagged(data):
    out = []
    for n in NS:
        c = np.unique(codes_of(data, n))
        out.append(c | (np.uint64(n) << np.uint64(56)))
    return np.concatenate(out)


def _merge(g, c, pend):
    allg = np.concatenate([g] + pend)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in pend])
    u, inv = np.unique(allg, return_inverse=True)
    cc = np.bincount(inv.ravel(), weights=allc).astype(np.int64)
    return u, cc


def train(partitions):
    g = np.zeros(0, dtype=np.uint64)
    c = np.zeros(0, dtype=np.int64)
    pend = []
    ns = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        pend.append(tagged(text))
        ns += 1
        if len(pend) >= 16:
            g, c = _merge(g, c, pend)
            pend = []
            k = c >= max(2, int(0.01 * ns))
            g, c = g[k], c[k]
    if pend:
        g, c = _merge(g, c, pend)
    ns = max(ns, 1)
    is4 = (g >> np.uint64(56)) == np.uint64(4)
    isstop = is4 & (c >= math.ceil(THRESHOLD * ns))
    stop = g[isstop]
    ok = c < THRESHOLD * ns
    rg, rc = g[ok], c[ok]
    dic = np.sort(rg[np.argsort(-rc, kind="stable")[:M]])
    return (len(stop).to_bytes(4, "little") + len(dic).to_bytes(4, "little")
            + stop.astype("<u8").tobytes() + dic.astype("<u8").tobytes())


def split_shared(shared):
    ns = int.from_bytes(shared[:4], "little")
    nd = int.from_bytes(shared[4:8], "little")
    o = 8
    stop = np.frombuffer(shared[o:o + 8 * ns], dtype="<u8"); o += 8 * ns
    dic = np.frombuffer(shared[o:o + 8 * nd], dtype="<u8")
    return stop, dic


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - MB) * 8


def _lookup(dic, codes):
    if not len(dic) or not len(codes):
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
    return dic[at] == codes, at


def build(text, shared):
    size = _size(shared)
    stop, dic = split_shared(shared)
    codes = tagged(text)
    hit, at = _lookup(stop, codes)
    codes = codes[~hit]
    bd = np.zeros(M, dtype=bool)
    hit, at = _lookup(dic, codes)
    bd[at[hit]] = True
    codes = codes[~hit]
    codes = codes[(codes >> np.uint64(56)) == np.uint64(4)]
    codes = codes & np.uint64((1 << 56) - 1)
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(bd, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary, query, shared):
    if shared not in _CACHE:
        s, d = split_shared(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(d.tolist())},
                          _size(shared))
    stop, dic, size = _CACHE[shared]
    L = len(query)
    for n in (7, 6, 5):
        tag = n << 56
        for i in range(L - n + 1):
            j = dic.get(int.from_bytes(query[i:i + n], "little") | tag)
            if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
                return False
    tag = 4 << 56
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        t = code | tag
        if t in stop:
            continue
        j = dic.get(t)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[MB + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END