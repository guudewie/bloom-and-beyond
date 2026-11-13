# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
DICT = 24576
PAD = 0xFFFFFFFF
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)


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
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop])
    rest, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:DICT]
    dic = np.sort(rest[order])
    if len(dic) < DICT:
        dic = np.concatenate([dic, np.full(DICT - len(dic), np.uint64(PAD), dtype=np.uint64)])
    return dic.astype("<u4").tobytes() + stop.astype("<u4").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    return arr[:DICT], arr[DICT:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT // 8 - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    allc = codes_of(text)
    codes = np.unique(allc)
    dic, stop = _split(shared)
    six = np.zeros(0, dtype=np.uint64)
    if len(allc) >= 3:
        a1 = np.minimum(np.searchsorted(stop, allc), max(len(stop) - 1, 0))
        fr = (stop[a1] == allc) if len(stop) else np.zeros(len(allc), bool)
        a2 = np.minimum(np.searchsorted(dic, allc), DICT - 1)
        fr = fr | (dic[a2] == allc)
        idx = np.nonzero(fr[:-2] & fr[2:])[0]
        if len(idx):
            s = allc[idx] | (allc[idx + 2] << np.uint64(16)) | np.uint64(1 << 62)
            sel = ((s * np.uint64(CONSTANTS[5])) >> np.uint64(61)) == 0
            six = np.unique(s[sel])
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(DICT, dtype=bool)
    if len(codes):
        at = np.minimum(np.searchsorted(dic, codes), DICT - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    codes = np.concatenate([codes, six])
    n = max(len(codes), 1)
    k = int(round(size / n * math.log(2)))
    k = max(1, min(len(CONSTANTS), k))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        dic, stop = _split(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {g: i for i, g in enumerate(dic.tolist()) if g != PAD})
    stop, dmap = _CACHE[shared]
    size = _size(shared)
    k = summary[0]
    off = 1 + DICT // 8
    M = 1 << 64
    for i in range(len(query) - 5):
        c1 = int.from_bytes(query[i:i + 4], "little")
        c2 = int.from_bytes(query[i + 2:i + 6], "little")
        if (c1 in stop or c1 in dmap) and (c2 in stop or c2 in dmap):
            code = int.from_bytes(query[i:i + 6], "little") | (1 << 62)
            if ((code * CONSTANTS[5]) % M) >> 61 != 0:
                continue
            for constant in CONSTANTS[:k]:
                position = (((code * constant) % M) >> 32) % size
                if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                    return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dmap.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS[:k]:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END