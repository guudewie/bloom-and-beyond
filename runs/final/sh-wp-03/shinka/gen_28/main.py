# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C = 0x9E3779B97F4A7C15
MID_CAP = 22000
MID_LOW = 0.25
CAP8 = 8000
LOW8 = 0.15
PRE = 100
CAP3 = 4000
LOW3 = 0.2
HI3 = 0.97


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes3(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 2, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(3):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _codes8(c4, freq):
    if len(c4) < 5:
        return np.zeros(0, dtype=np.uint64)
    f = np.isin(c4, freq)
    v = f[:-4] & f[4:]
    c8 = c4[:-4] | (c4[4:] << np.uint64(32))
    return np.unique(c8[v])


def train(partitions) -> bytes:
    sampled = []
    s3 = []
    pre_texts = []
    s8 = []
    freq = None
    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        c4 = codes_of(t)
        sampled.append(np.unique(c4))
        s3.append(np.unique(codes3(t)))
        if freq is None:
            pre_texts.append(c4)
            if len(pre_texts) >= PRE:
                g, c = np.unique(np.concatenate(sampled), return_counts=True)
                freq = np.sort(g[c >= 0.6 * LOW8 * len(sampled)])
                for x in pre_texts:
                    s8.append(_codes8(x, freq))
                pre_texts = []
        else:
            s8.append(_codes8(c4, freq))
    if freq is None:
        g, c = np.unique(np.concatenate(sampled), return_counts=True)
        freq = np.sort(g[c >= 0.6 * LOW8 * len(sampled)])
        for x in pre_texts:
            s8.append(_codes8(x, freq))
    n = len(sampled)
    g8, cnt8 = np.unique(np.concatenate(s8), return_counts=True)
    sel8 = (cnt8 >= LOW8 * n) & (cnt8 < 0.95 * n)
    g8, cnt8 = g8[sel8], cnt8[sel8]
    o8 = np.argsort(-cnt8, kind="stable")[:CAP8]
    big = np.sort(g8[o8])
    big = big[:(len(big) // 8) * 8]
    g3, cnt3 = np.unique(np.concatenate(s3), return_counts=True)
    sel3 = (cnt3 >= LOW3 * n) & (cnt3 < HI3 * n)
    g3, cnt3 = g3[sel3], cnt3[sel3]
    o3 = np.argsort(-cnt3, kind="stable")[:CAP3]
    tri = np.sort(g3[o3])
    tri = tri[:(len(tri) // 8) * 8]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi])
    sel = (counts < hi) & (counts >= MID_LOW * n)
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = np.sort(mg[order])
    mid = mid[:(len(mid) // 8) * 8]
    head = np.array([len(stop), len(mid), len(big), len(tri)], dtype="<u4").tobytes()
    return (head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()
            + big.astype("<u8").tobytes() + tri.astype("<u4").tobytes())


def _parse(shared):
    ns, nm, nb, nt = (int(x) for x in np.frombuffer(shared[:16], dtype="<u4"))
    o = 16
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
    o += 4 * ns
    mid = np.frombuffer(shared[o:o + 4 * nm], dtype="<u4").astype(np.uint64)
    o += 4 * nm
    big = np.frombuffer(shared[o:o + 8 * nb], dtype="<u8").astype(np.uint64)
    o += 8 * nb
    tri = np.frombuffer(shared[o:o + 4 * nt], dtype="<u4").astype(np.uint64)
    return stop, mid, big, tri


def _mark(arr, codes):
    bits = np.zeros(len(arr), dtype=bool)
    if len(arr) and len(codes):
        at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
        hit = arr[at] == codes
        bits[at[hit]] = True
        return bits, hit
    return bits, np.zeros(len(codes), dtype=bool)


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, big, tri = _parse(shared)
    midbytes = len(mid) // 8
    bigbytes = len(big) // 8
    tribytes = len(tri) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
            - midbytes - bigbytes - tribytes) * 8
    c4 = codes_of(text)
    if len(c4) >= 5:
        c8 = np.unique(c4[:-4] | (c4[4:] << np.uint64(32)))
    else:
        c8 = np.zeros(0, dtype=np.uint64)
    bigbits, _ = _mark(big, c8)
    tribits, _ = _mark(tri, np.unique(codes3(text)))
    codes = np.unique(c4)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits, hit = _mark(mid, codes)
    codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bigbits, bitorder="little").tobytes()
            + np.packbits(tribits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, mid, big, tri = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(mid.tolist())}, len(mid) // 8,
                          {c: i for i, c in enumerate(big.tolist())}, len(big) // 8,
                          {c: i for i, c in enumerate(tri.tolist())}, len(tri) // 8)
    stop, mid, midbytes, big, bigbytes, tri, tribytes = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
            - midbytes - bigbytes - tribytes) * 8
    M = 1 << 64
    if tri:
        o = midbytes + bigbytes
        for i in range(len(query) - 2):
            j = tri.get(int.from_bytes(query[i:i + 3], "little"))
            if j is not None and not (summary[o + (j >> 3)] >> (j & 7)) & 1:
                return False
    if big:
        for i in range(len(query) - 7):
            j = big.get(int.from_bytes(query[i:i + 8], "little"))
            if j is not None and not (summary[midbytes + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = midbytes + bigbytes + tribytes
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