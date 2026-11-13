# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.95
C = 0x9E3779B97F4A7C15
MID_CAP = 24000
MID_LOW = 0.22
CAP8 = 7000
LOW8 = 0.15
PRE = 100


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _codes8(c4, freq):
    if len(c4) < 5:
        return np.zeros(0, dtype=np.uint64)
    f = np.isin(c4, freq)
    v = f[:-4] & f[4:]
    c8 = c4[:-4] | (c4[4:] << np.uint64(32))
    return np.unique(c8[v])


def _freq_from(sampled):
    g, c = np.unique(np.concatenate(sampled), return_counts=True)
    return np.sort(g[c >= 0.6 * LOW8 * len(sampled)])


def _select_big(s8, n):
    g8, cnt8 = np.unique(np.concatenate(s8), return_counts=True)
    sel = (cnt8 >= LOW8 * n) & (cnt8 < 0.95 * n)
    g8, cnt8 = g8[sel], cnt8[sel]
    o = np.argsort(-cnt8, kind="stable")[:CAP8]
    big = np.sort(g8[o])
    return big[:(len(big) // 8) * 8]


def _select_4(sampled):
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi])
    sel = (counts < hi) & (counts >= MID_LOW * n)
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = np.sort(mg[order])
    return stop, mid[:(len(mid) // 8) * 8]


def train(partitions) -> bytes:
    sampled, pre, s8, freq = [], [], [], None
    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        c4 = codes_of(t)
        sampled.append(np.unique(c4))
        if freq is None:
            pre.append(c4)
            if len(pre) >= PRE:
                freq = _freq_from(sampled)
                s8.extend(_codes8(x, freq) for x in pre)
                pre = []
        else:
            s8.append(_codes8(c4, freq))
    if freq is None:
        freq = _freq_from(sampled)
        s8.extend(_codes8(x, freq) for x in pre)
    big = _select_big(s8, len(sampled))
    stop, mid = _select_4(sampled)
    head = np.array([len(stop), len(mid), len(big)], dtype="<u4").tobytes()
    return (head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()
            + big.astype("<u8").tobytes())


def _parse(shared):
    ns, nm, nb = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
    o += 4 * ns
    mid = np.frombuffer(shared[o:o + 4 * nm], dtype="<u4").astype(np.uint64)
    o += 4 * nm
    big = np.frombuffer(shared[o:o + 8 * nb], dtype="<u8").astype(np.uint64)
    return stop, mid, big


def _bloom_size(shared, midbytes, bigbytes):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - midbytes - bigbytes) * 8


def _exact_bits(keys, values):
    bits = np.zeros(len(keys), dtype=bool)
    if len(keys) and len(values):
        at = np.minimum(np.searchsorted(keys, values), len(keys) - 1)
        hit = keys[at] == values
        bits[at[hit]] = True
        return bits, hit
    return bits, np.zeros(len(values), dtype=bool)


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, big = _parse(shared)
    size = _bloom_size(shared, len(mid) // 8, len(big) // 8)
    c4 = codes_of(text)
    if len(c4) >= 5:
        c8 = np.unique(c4[:-4] | (c4[4:] << np.uint64(32)))
    else:
        c8 = np.zeros(0, dtype=np.uint64)
    bigbits, _ = _exact_bits(big, c8)
    codes = np.unique(c4)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits, hit = _exact_bits(mid, codes)
    codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bigbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def _state(shared):
    st = _CACHE.get(shared)
    if st is None:
        stop, mid, big = _parse(shared)
        mb, bb = len(mid) // 8, len(big) // 8
        st = (frozenset(stop.tolist()),
              {c: i for i, c in enumerate(mid.tolist())}, mb,
              {c: i for i, c in enumerate(big.tolist())}, bb,
              _bloom_size(shared, mb, bb))
        _CACHE[shared] = st
    return st


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    stop, mid, midbytes, big, bigbytes, size = _state(shared)
    M = 1 << 64
    if big:
        for i in range(len(query) - 7):
            j = big.get(int.from_bytes(query[i:i + 8], "little"))
            if j is not None and not (summary[midbytes + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = midbytes + bigbytes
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