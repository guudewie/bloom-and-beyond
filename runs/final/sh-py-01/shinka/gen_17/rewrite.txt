# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
STEP5 = 30
THRESHOLD = 0.99
M = 16000
M5 = 12000
C1 = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n=4) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    s5 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP5 == 0:
            s5.append(np.unique(codes_of(text, 5)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    cut = math.ceil(THRESHOLD * len(sampled))
    stop = grams[counts >= cut]
    rest_mask = counts < cut
    rg, rc = grams[rest_mask], counts[rest_mask]
    order = np.argsort(-rc, kind="stable")[:M]
    bm = np.sort(rg[order])
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    f = c5 / len(s5 if False else [0]) if False else c5.astype(float) / max(1, math.ceil(PARTITIONS / STEP5))
    keep = (f >= 0.15) & (f <= 0.97)
    g5, f = g5[keep], f[keep]
    o5 = np.argsort(np.abs(f - 0.5), kind="stable")[:M5]
    bm5 = np.sort(g5[o5])
    head = np.array([len(stop), len(bm), len(bm5)], dtype="<u8")
    return np.concatenate([head, stop, bm, bm5]).astype("<u8").tobytes()


def _parse(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    ns, nb, n5 = int(arr[0]), int(arr[1]), int(arr[2])
    a = 3
    return arr[a:a + ns], arr[a + ns:a + ns + nb], arr[a + ns + nb:a + ns + nb + n5]


def _sizes(shared, nb, n5):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmbytes = (nb + 7) // 8
    b5 = (n5 + 7) // 8
    return bmbytes, b5, (total - bmbytes - b5) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, bm, bm5 = _parse(shared)
    bmbytes, b5, size = _sizes(shared, len(bm), len(bm5))
    codes = np.unique(codes_of(text))
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isbm, at = _member(bm, codes)
    bmbits = np.zeros(bmbytes * 8, dtype=bool)
    bmbits[at[isbm]] = True
    c5 = np.unique(codes_of(text, 5))
    is5, at5 = _member(bm5, c5)
    bits5 = np.zeros(b5 * 8, dtype=bool)
    bits5[at5[is5]] = True
    rest = codes[~isbm]
    bits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(bmbits, bitorder="little").tobytes()
            + np.packbits(bits5, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, bm, bm5 = _parse(shared)
        bmbytes, b5, size = _sizes(shared, len(bm), len(bm5))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(bm.tolist())},
             {g: i for i, g in enumerate(bm5.tolist())}, bmbytes, b5, size)
        _CACHE[shared] = c
    stop, bmidx, idx5, bmbytes, b5, size = c
    for i in range(len(query) - 4):
        j = idx5.get(int.from_bytes(query[i:i + 5], "little"))
        if j is not None and not (summary[bmbytes + (j >> 3)] >> (j & 7)) & 1:
            return False
    off = bmbytes + b5
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = bmidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END