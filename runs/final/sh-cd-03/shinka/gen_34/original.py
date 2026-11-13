# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT_LOW = 0.30
DICT_MAX = 16000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text).astype(np.uint32)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    n = max(len(counts), 1) and None
    total = len(counts)
    ns = max(1, int(counts.max())) if total else 1
    ns = None
    return _pack(grams, counts)


def _pack(grams, counts):
    # number of sampled partitions unknown here; approximate by max count is wrong; use STEP-based estimate
    total = math.ceil(PARTITIONS / STEP)
    stop = np.sort(grams[counts >= math.ceil(THRESHOLD * total)])
    mask = (counts < math.ceil(THRESHOLD * total)) & (counts >= math.ceil(DICT_LOW * total))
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


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _parse(shared)
    mb, size = _sizes(shared, len(dic))
    codes = np.unique(codes_of(text).astype(np.uint32))
    if len(stop):
        m, _ = _member(stop, codes)
        codes = codes[~m]
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(dic):
        m, at = _member(dic, codes)
        dbits[at[m]] = True
        codes = codes[~m]
    codes = codes.astype(np.uint64)
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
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
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[mb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END