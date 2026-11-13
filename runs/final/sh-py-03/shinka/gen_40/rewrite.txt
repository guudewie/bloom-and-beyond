# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
M = 20000
SAMP = 32
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)
H8 = 0xD6E8FEB86659FD93
SALT = 0xA0761D6478BD642F
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes8_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - 7, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(8):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32)
               for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop].astype(np.uint64))
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:M]
    freq = np.sort(rg[order].astype(np.uint64))
    freq = np.concatenate([freq, np.full(M - len(freq), 0xFFFFFFFF, dtype=np.uint64)])
    head = np.array([len(stop)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes()


def _parse(shared):
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    freq = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, freq


def _size(shared, fb):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = _parse(shared)
    m = len(freq)
    fb = (m + 7) // 8
    size = _size(shared, fb)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(fb * 8, dtype=bool)
    if m and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), m - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    c8 = np.unique(codes8_of(text))
    with np.errstate(over="ignore"):
        h8 = c8 * np.uint64(H8)
        top = h8 >> np.uint64(40)
        keep = (top % np.uint64(SAMP)) == 0
        h8 = h8[keep]
        mixed = (h8 ^ np.uint64(SALT)) * np.uint64(ALLC[1])
    p8 = (mixed >> np.uint64(32)) % np.uint64(size)
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes) + len(p8), 1)
    k = int(min(3, max(1, round(0.693 * size / n))))
    with np.errstate(over="ignore"):
        for c in ALLC[:k]:
            positions = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
            bits[positions.astype(np.int64)] = True
    bits[p8.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, f = _parse(shared)
        fl = f.tolist()
        fb = (len(fl) + 7) // 8
        _CACHE[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(fl)},
                          fb, _size(shared, fb))
    stop, fidx, fb, size = _CACHE[shared]
    consts = ALLC[:summary[0]]
    base = 1 + fb
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for c in consts:
            p = (((code * c) & MASK) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    for i in range(len(query) - 7):
        code = int.from_bytes(query[i:i + 8], "little")
        h = (code * H8) & MASK
        if ((h >> 40) % SAMP) != 0:
            continue
        p = ((((h ^ SALT) * ALLC[1]) & MASK) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END