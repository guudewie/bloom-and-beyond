# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
DICT = 16384
PAD = 0xFFFFFFFFFF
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
    return dic.astype("<u8").tobytes() + stop.astype("<u8").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    return arr[:DICT], arr[DICT:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT // 8 - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    allc = codes_of(text)
    codes = np.unique(allc)
    dic, stop = _split(shared)
    six = np.zeros(0, dtype=np.uint64)
    if len(stop) and len(allc) >= 3:
        at = np.minimum(np.searchsorted(stop, allc), len(stop) - 1)
        ins = stop[at] == allc
        ok = ins[:-2] & ins[1:-1] & ins[2:]
        idx = np.nonzero(ok)[0]
        if len(idx):
            six = np.unique(allc[idx] | (allc[idx + 2] << np.uint64(16)) | np.uint64(1 << 62))
        ok2 = ins[:-1] & ins[1:]
        idx2 = np.nonzero(ok2)[0]
        if len(idx2):
            five = np.unique(allc[idx2] | (allc[idx2 + 1] << np.uint64(8)) | np.uint64(1 << 61))
            six = np.concatenate([six, five])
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
    for i in range(len(query) - 4):
        if (int.from_bytes(query[i:i + 4], "little") in stop
                and int.from_bytes(query[i + 1:i + 5], "little") in stop):
            code = int.from_bytes(query[i:i + 5], "little") | (1 << 61)
            for constant in CONSTANTS[:k]:
                position = (((code * constant) % (1 << 64)) >> 32) % size
                if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                    return False
    for i in range(len(query) - 5):
        if (int.from_bytes(query[i:i + 4], "little") in stop
                and int.from_bytes(query[i + 1:i + 5], "little") in stop
                and int.from_bytes(query[i + 2:i + 6], "little") in stop):
            code = int.from_bytes(query[i:i + 6], "little") | (1 << 62)
            for constant in CONSTANTS[:k]:
                position = (((code * constant) % (1 << 64)) >> 32) % size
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