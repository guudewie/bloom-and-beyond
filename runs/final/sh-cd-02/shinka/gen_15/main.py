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
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT = 24576


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop])
    rest, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:DICT]
    dic = np.sort(rest[order])
    if len(dic) < DICT:
        dic = np.concatenate([dic, np.full(DICT - len(dic), np.uint64(0xFFFFFFFF), dtype=np.uint64)])
    return dic.astype("<u4").tobytes() + stop.astype("<u4").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    return arr[:DICT], arr[DICT:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT // 8) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    codes = np.unique(codes_of(text))
    dic, stop = _split(shared)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(DICT, dtype=bool)
    if len(codes):
        at = np.minimum(np.searchsorted(dic, codes), DICT - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    head = np.packbits(dbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        dic, stop = _split(shared)
        _STOP_SETS[shared] = (frozenset(stop.tolist()),
                              {g: i for i, g in enumerate(dic.tolist())})
    stop, dmap = _STOP_SETS[shared]
    size = _size(shared)
    off = DICT // 8
    c0 = CONSTANTS[0]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dmap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        position = (((code * c0) % (1 << 64)) >> 32) % size
        if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END