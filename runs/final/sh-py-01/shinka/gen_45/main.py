# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
M = 20000
C1 = 0x9E3779B97F4A7C15
C3 = 0xD6E8FEB86659FD93
MASK = (1 << 64) - 1


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    cut = math.ceil(THRESHOLD * len(sampled))
    stop = grams[counts >= cut]
    rest_mask = counts < cut
    rg, rc = grams[rest_mask], counts[rest_mask]
    order = np.argsort(-rc, kind="stable")[:M]
    bm = np.sort(rg[order])
    head = np.array([len(stop), len(bm)], dtype="<u8")
    return np.concatenate([head, stop, bm]).astype("<u8").tobytes()


def _parse(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    ns, nb = int(arr[0]), int(arr[1])
    return arr[2:2 + ns], arr[2 + ns:2 + ns + nb]


def _sizes(shared, nb):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmbytes = (nb + 7) // 8
    return bmbytes, (total - bmbytes) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, bm = _parse(shared)
    bmbytes, size = _sizes(shared, len(bm))
    allc = codes_of(text)
    codes = np.unique(allc)
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isbm, at = _member(bm, codes)
    bmbits = np.zeros(bmbytes * 8, dtype=bool)
    bmbits[at[isbm]] = True
    rest = codes[~isbm]
    bits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    # 6-grams composed solely of bitmap grams
    pb, _ = _member(bm, allc)
    if len(pb) >= 3:
        ok = pb[:-2] & pb[1:-1] & pb[2:]
        c6 = codes_of(text, 6)
        c6 = np.unique(c6[:len(ok)][ok[:len(c6)]])
        if len(c6):
            p6 = ((c6 * np.uint64(C3)) >> np.uint64(32)) % np.uint64(size)
            bits[p6.astype(np.int64)] = True
    return (np.packbits(bmbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, bm = _parse(shared)
        bmbytes, size = _sizes(shared, len(bm))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(bm.tolist())}, bmbytes, size)
        _CACHE[shared] = c
    stop, bmidx, bmbytes, size = c
    L = len(query) - N + 1
    if L <= 0:
        return True
    inb = [False] * L
    for i in range(L):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = bmidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            inb[i] = True
            continue
        p = (((code * C1) & MASK) >> 32) % size
        if not (summary[bmbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    for i in range(L - 2):
        if inb[i] and inb[i + 1] and inb[i + 2]:
            code = int.from_bytes(query[i:i + 6], "little")
            p = (((code * C3) & MASK) >> 32) % size
            if not (summary[bmbytes + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END