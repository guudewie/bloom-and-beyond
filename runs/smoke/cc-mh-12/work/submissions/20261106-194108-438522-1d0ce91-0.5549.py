import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.95
EXACT = 28672
E6 = 8192
E7 = 4000
TAG7 = np.uint64(2 << 56)
RATIO = 0.9
TAG = np.uint64(1 << 56)
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes, N=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled, s6, s7 = [], [], []
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(t)))
            s6.append(np.unique(codes_of(t, 6)))
            s7.append(np.unique(codes_of(t, 7)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    nsamp = len(sampled)
    del sampled
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    m = np.uint64(0xFFFFFFFF)
    mc = None
    for sh in (0, 8, 16):
        q = (g6 >> np.uint64(sh)) & m
        at = np.minimum(np.searchsorted(grams, q), len(grams) - 1)
        cc = np.where(grams[at] == q, counts[at], 0)
        mc = cc if mc is None else np.minimum(mc, cc)
    bad = (c6 >= 0.95 * nsamp) | (c6 >= RATIO * mc)
    g7, c7 = np.unique(np.concatenate(s7), return_counts=True)
    del s7
    m6 = np.uint64((1 << 48) - 1)
    mc7 = None
    for q in (g7 & m6, g7 >> np.uint64(8)):
        at = np.minimum(np.searchsorted(g6, q), len(g6) - 1)
        cc = np.where(g6[at] == q, c6[at], 0)
        mc7 = cc if mc7 is None else np.minimum(mc7, cc)
    bad7 = (c7 >= 0.95 * nsamp) | (c7 >= RATIO * mc7)
    g7 = g7[np.argsort(np.where(bad7, 0, -c7), kind="stable")[:E7]] | TAG7
    g6 = g6[np.argsort(np.where(bad, 0, -c6), kind="stable")[:E6]] | TAG
    s = counts >= math.ceil(THRESHOLD * nsamp)
    stop = grams[s]
    g, c = grams[~s], counts[~s]
    ex = np.sort(np.concatenate((g[np.argsort(-c, kind="stable")[:EXACT - E6 - E7]], g6, g7)))
    return np.uint64(len(stop)).tobytes() + stop.astype("<u8").tobytes() + ex.astype("<u8").tobytes()


def _parse(shared):
    k = int(np.frombuffer(shared, dtype="<u8", count=1)[0])
    stop = np.frombuffer(shared, dtype="<u8", count=k, offset=8)
    ex = np.frombuffer(shared, dtype="<u8", offset=8 + 8 * k)
    return stop, ex


def _bsize(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - EXACT // 8) * 8


def _find(arr, codes):
    if not len(arr):
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    size = _bsize(shared)
    stop, ex = _parse(shared)
    codes = np.unique(codes_of(text))
    c6 = np.unique(codes_of(text, 6)) | TAG
    isstop, _ = _find(stop, codes)
    isex, at = _find(ex, codes)
    exbits = np.zeros(EXACT, dtype=bool)
    exbits[at[isex]] = True
    i6, a6 = _find(ex, c6)
    exbits[a6[i6]] = True
    c7 = np.unique(codes_of(text, 7)) | TAG7
    i7, a7 = _find(ex, c7)
    exbits[a7[i7]] = True
    rest = codes[~isstop & ~isex]
    bits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return np.packbits(exbits, bitorder="little").tobytes() + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, ex = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()), {g: i for i, g in enumerate(ex.tolist())})
    stop, ex = _CACHE[shared]
    size = _bsize(shared)
    base = EXACT // 8
    for i in range(len(query) - 5):
        j = ex.get(int.from_bytes(query[i:i + 6], "little") | (1 << 56))
        if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
            return False
    for i in range(len(query) - 6):
        j = ex.get(int.from_bytes(query[i:i + 7], 'little') | (2 << 56))
        if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
            return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = ex.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
