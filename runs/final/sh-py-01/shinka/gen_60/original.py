# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
M = 22000  # exact bitmap grams
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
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
    head = np.array([len(stop), len(bm)], dtype=np.uint64)
    return np.concatenate([head, stop, bm]).astype("<u4").tobytes()


def _parse(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    ns, nb = int(arr[0]), int(arr[1])
    return arr[2:2 + ns], arr[2 + ns:2 + ns + nb]


def _sizes(shared, nb):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1  # 1 header byte
    bmbytes = (nb + 7) // 8
    return bmbytes, (total - bmbytes) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, bm = _parse(shared)
    bmbytes, size = _sizes(shared, len(bm))
    codes = np.unique(codes_of(text))
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isbm, at = _member(bm, codes)
    bmbits = np.zeros(bmbytes * 8, dtype=bool)
    bmbits[at[isbm]] = True
    rest = codes[~isbm]
    n = len(rest)
    k = 6 if n == 0 else max(1, min(6, int(round(size / n * math.log(2)))))
    bits = np.zeros(size, dtype=bool)
    if n:
        h1 = (rest * np.uint64(C1)) >> np.uint64(32)
        h2 = ((rest * np.uint64(C2)) >> np.uint64(32)) | np.uint64(1)
        for i in range(k):
            pos = (h1 + np.uint64(i) * h2) % np.uint64(size)
            bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(bmbits, bitorder="little").tobytes()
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
    if len(query) < N:
        return True
    k = summary[0]
    base = 1 + bmbytes
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = bmidx.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        h1 = ((code * C1) & MASK) >> 32
        h2 = (((code * C2) & MASK) >> 32) | 1
        for t in range(k):
            p = ((h1 + t * h2) & MASK) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END