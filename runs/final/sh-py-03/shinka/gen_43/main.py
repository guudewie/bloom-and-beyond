# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
M = 12000
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)
SALT = 0x5BD1E9955BD1E995


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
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


def _member(arr, codes):
    if not len(arr) or not len(codes):
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = _parse(shared)
    m = len(freq)
    fb = (m + 7) // 8
    size = _size(shared, fb)
    buf = np.frombuffer(text, dtype=np.uint8)
    allc = codes_of(text)
    ins, _ = _member(stop, allc)
    inf, _ = _member(freq, allc)
    common = ins | inf
    w5 = max(len(allc) - 1, 0)
    if w5:
        c5 = allc[:w5] | (buf[4:4 + w5].astype(np.uint64) << np.uint64(32))
        c5 = np.unique(c5[common[:w5] & common[1:w5 + 1]]) ^ np.uint64(SALT)
    else:
        c5 = np.zeros(0, dtype=np.uint64)
    codes = np.unique(allc)
    s, _ = _member(stop, codes)
    codes = codes[~s]
    fbits = np.zeros(fb * 8, dtype=bool)
    hit, at = _member(freq, codes)
    fbits[at[hit]] = True
    codes = codes[~hit]
    keys = np.concatenate([codes, c5])
    bits = np.zeros(size, dtype=bool)
    n = max(len(keys), 1)
    k = int(min(4, max(1, round(0.693 * size / n))))
    for c in ALLC[:k]:
        positions = ((keys * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}
MASK = (1 << 64) - 1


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

    def bloom(code):
        for c in consts:
            p = (((code * c) & MASK) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
        return True

    flags = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            flags.append(True)
            continue
        j = fidx.get(code)
        if j is not None:
            flags.append(True)
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        flags.append(False)
        if not bloom(code):
            return False
    for i in range(len(query) - 4):
        if flags[i] and flags[i + 1]:
            code = int.from_bytes(query[i:i + 5], "little") ^ SALT
            if not bloom(code):
                return False
    return True
# EVOLVE-BLOCK-END