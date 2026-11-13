# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
CONST = 0x9E3779B97F4A7C15
CONST5 = 0xC2B2AE3D27D4EB4F
DICT_LOW = 0.25
DICT_MAX = 20000
M64 = (1 << 64) - 1


def codes_n(data: bytes, n) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_n(text, 4).astype(np.uint32)) for i, text in enumerate(partitions) if i % STEP == 0]
    ns = len(sampled)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    stop = np.sort(grams[counts >= math.ceil(THRESHOLD * ns)])
    mask = (counts < math.ceil(THRESHOLD * ns)) & (counts >= math.ceil(DICT_LOW * ns))
    dg, dc = grams[mask], counts[mask]
    order = np.argsort(-dc, kind="stable")[:DICT_MAX]
    dic = np.sort(dg[order])
    head = np.array([len(stop), len(dic)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


def _parse(shared):
    if len(shared) < 8:
        return np.zeros(0, np.uint32), np.zeros(0, np.uint32)
    ns, nd = np.frombuffer(shared[:8], dtype="<u4")
    ns, nd = int(ns), int(nd)
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4")
    dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd], dtype="<u4")
    return stop, dic


def _sizes(shared, nd):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mb = (nd + 7) // 8
    return mb, (total - mb) * 8


def _isin(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, dic = _parse(shared)
    mb, size = _sizes(shared, len(dic))
    allc = codes_n(text, 4).astype(np.uint32)
    codes = np.unique(allc)
    ms, _ = _isin(stop, codes)
    md, at = _isin(dic, codes)
    dbits = np.zeros(mb * 8, dtype=bool)
    dbits[at[md & ~ms]] = True
    rest = codes[~ms & ~md].astype(np.uint64)
    bits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    # frequent-pair 5-grams
    if len(allc) >= 2:
        fset = np.unique(np.concatenate([stop, dic]))
        fm, _ = _isin(fset, allc)
        sel = fm[:-1] & fm[1:]
        c5 = np.unique(codes_n(text, 5)[sel])
        pos5 = ((c5 * np.uint64(CONST5)) >> np.uint64(32)) % np.uint64(size)
        bits[pos5.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _parse(shared)
        mb, size = _sizes(shared, len(dic))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())}, mb, size)
        _CACHE[shared] = c
    stop, dic, mb, size = c
    freq = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            freq.append(True)
            continue
        idx = dic.get(code)
        if idx is not None:
            freq.append(True)
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        freq.append(False)
        position = (((code * CONST) & M64) >> 32) % size
        if not (summary[mb + (position >> 3)] >> (position & 7)) & 1:
            return False
    for i in range(len(freq) - 1):
        if freq[i] and freq[i + 1]:
            code = int.from_bytes(query[i:i + 5], "little")
            position = (((code * CONST5) & M64) >> 32) % size
            if not (summary[mb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END