# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


M = 24000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32)
               for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    grams = grams.astype(np.uint64)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop])
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:M]
    freq = np.sort(rg[order])
    freq = np.concatenate([freq, np.full(M - len(freq), 0xFFFFFFFF, dtype=np.uint64)])
    head = np.array([len(stop)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes()


def _parse(shared):
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    freq = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, freq


def _size(shared, m):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - (m + 7) // 8 - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = _parse(shared)
    m = len(freq)
    size = _size(shared, m)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(((m + 7) // 8) * 8, dtype=bool)
    if m and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), m - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    n = len(codes)
    k = 6 if n == 0 else int(round(math.log(2) * size / n))
    k = max(1, min(6, k))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, f = _parse(shared)
        fl = f.tolist()
        _STOP_SETS[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(fl)},
                              len(fl), _size(shared, len(fl)))
    stop, fidx, m, size = _STOP_SETS[shared]
    k = summary[0]
    consts = CONSTANTS[:k]
    fb = 1 + (m + 7) // 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[fb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END