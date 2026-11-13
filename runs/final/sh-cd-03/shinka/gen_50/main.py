# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
CONST = 0x9E3779B97F4A7C15
DICT_LOW = 0.25
DICT_MAX = 20000
CONST5 = 0xC2B2AE3D27D4EB4F


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text).astype(np.uint32)) for i, text in enumerate(partitions) if i % STEP == 0]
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


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _parse(shared)
    mb, size = _sizes(shared, len(dic))
    allc = codes_of(text).astype(np.uint32)
    codes = np.unique(allc)
    c5 = np.zeros(0, dtype=np.uint64)
    if len(stop) and len(allc) >= 2:
        a2 = np.minimum(np.searchsorted(stop, allc), len(stop) - 1)
        sm = stop[a2] == allc
        sel = sm[:-1] & sm[1:]
        buf = np.frombuffer(text, dtype=np.uint8)
        idx = np.nonzero(sel)[0]
        c5 = allc[idx].astype(np.uint64) | (buf[idx + 4].astype(np.uint64) << np.uint64(32))
        c5 = np.unique(c5)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(dic):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        m = dic[at] == codes
        dbits[at[m]] = True
        codes = codes[~m]
    codes = codes.astype(np.uint64)
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    if len(c5):
        p5 = ((c5 * np.uint64(CONST5)) >> np.uint64(32)) % np.uint64(size)
        bits[p5.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _parse(shared)
        mb, size = _sizes(shared, len(dic))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())}, mb, size)
        _CACHE[shared] = c
    stop, dic, mb, size = c
    prev = False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            if prev:
                c5 = int.from_bytes(query[i - 1:i + N], "little")
                p = (((c5 * CONST5) % (1 << 64)) >> 32) % size
                if not (summary[mb + (p >> 3)] >> (p & 7)) & 1:
                    return False
            prev = True
            continue
        prev = False
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[mb + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END