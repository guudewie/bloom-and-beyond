# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C = 0x9E3779B97F4A7C15
MID_CAP = 20000
MID_LOW = 0.25
CAP8 = 6000
CAP6 = 6000
LOW8 = 0.15
PRE = 100


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _c8(c4):
    return c4[:-4] | (c4[4:] << np.uint64(32))


def _c6(c4):
    return c4[:-2] | ((c4[2:] >> np.uint64(16)) << np.uint64(32))


def _codes8(c4, freq):
    if len(c4) < 5:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64)
    f = np.isin(c4, freq)
    v8 = f[:-4] & f[4:]
    v6 = f[:-2] & f[2:]
    return np.unique(_c8(c4)[v8]), np.unique(_c6(c4)[v6])


def _pick(lst, n, cap):
    g, c = np.unique(np.concatenate(lst), return_counts=True)
    s = (c >= LOW8 * n) & (c < 0.95 * n)
    g, c = g[s], c[s]
    o = np.argsort(-c, kind="stable")[:cap]
    b = np.sort(g[o])
    return b[:(len(b) // 8) * 8]


def train(partitions) -> bytes:
    sampled = []
    pre_texts = []
    s8 = []
    s6 = []
    freq = None

    def proc(x):
        a, b = _codes8(x, freq)
        s8.append(a)
        s6.append(b)

    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        c4 = codes_of(t)
        sampled.append(np.unique(c4))
        if freq is None:
            pre_texts.append(c4)
            if len(pre_texts) >= PRE:
                g, c = np.unique(np.concatenate(sampled), return_counts=True)
                freq = np.sort(g[c >= 0.6 * LOW8 * len(sampled)])
                for x in pre_texts:
                    proc(x)
                pre_texts = []
        else:
            proc(c4)
    if freq is None:
        g, c = np.unique(np.concatenate(sampled), return_counts=True)
        freq = np.sort(g[c >= 0.6 * LOW8 * len(sampled)])
        for x in pre_texts:
            proc(x)
    n = len(sampled)
    big = _pick(s8, n, CAP8)
    b6 = _pick(s6, n, CAP6)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi])
    sel = (counts < hi) & (counts >= MID_LOW * n)
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = np.sort(mg[order])
    mid = mid[:(len(mid) // 8) * 8]
    head = np.array([len(stop), len(mid), len(big), len(b6)], dtype="<u4").tobytes()
    return (head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()
            + big.astype("<u8").tobytes() + b6.astype("<u8").tobytes())


def _parse(shared):
    ns, nm, nb, n6 = (int(x) for x in np.frombuffer(shared[:16], dtype="<u4"))
    o = 16
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
    o += 4 * ns
    mid = np.frombuffer(shared[o:o + 4 * nm], dtype="<u4").astype(np.uint64)
    o += 4 * nm
    big = np.frombuffer(shared[o:o + 8 * nb], dtype="<u8").astype(np.uint64)
    o += 8 * nb
    b6 = np.frombuffer(shared[o:o + 8 * n6], dtype="<u8").astype(np.uint64)
    return stop, mid, big, b6


def _mark(lst, vals):
    bits = np.zeros(len(lst), dtype=bool)
    if len(lst) and len(vals):
        at = np.minimum(np.searchsorted(lst, vals), len(lst) - 1)
        hit = lst[at] == vals
        bits[at[hit]] = True
    return bits


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, big, b6 = _parse(shared)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
            - len(mid) // 8 - len(big) // 8 - len(b6) // 8) * 8
    c4 = codes_of(text)
    if len(c4) >= 5:
        bigbits = _mark(big, np.unique(_c8(c4)))
    else:
        bigbits = np.zeros(len(big), dtype=bool)
    if len(c4) >= 3:
        b6bits = _mark(b6, np.unique(_c6(c4)))
    else:
        b6bits = np.zeros(len(b6), dtype=bool)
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
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bigbits, bitorder="little").tobytes()
            + np.packbits(b6bits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, mid, big, b6 = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(mid.tolist())}, len(mid) // 8,
                          {c: i for i, c in enumerate(big.tolist())}, len(big) // 8,
                          {c: i for i, c in enumerate(b6.tolist())}, len(b6) // 8)
    stop, mid, midbytes, big, bigbytes, b6, b6bytes = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
            - midbytes - bigbytes - b6bytes) * 8
    M = 1 << 64
    if big:
        for i in range(len(query) - 7):
            j = big.get(int.from_bytes(query[i:i + 8], "little"))
            if j is not None and not (summary[midbytes + (j >> 3)] >> (j & 7)) & 1:
                return False
    if b6:
        o6 = midbytes + bigbytes
        for i in range(len(query) - 5):
            j = b6.get(int.from_bytes(query[i:i + 6], "little"))
            if j is not None and not (summary[o6 + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = midbytes + bigbytes + b6bytes
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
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