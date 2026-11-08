# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
DLOW = 0.15
DMAX = 26000
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    if not sampled:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stopm = counts >= math.ceil(THRESHOLD * n)
    stop = grams[stopm]
    mid = (~stopm) & (counts >= max(1, math.ceil(DLOW * n)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    return (np.array([len(stop)], dtype="<u4").tobytes() + stop.astype("<u4").tobytes()
            + mg.astype("<u4").tobytes())


_SPLIT = {}


def split_shared(shared):
    r = _SPLIT.get(shared)
    if r is None:
        if not shared:
            r = (np.zeros(0, np.uint64), np.zeros(0, np.uint64))
        else:
            arr = np.frombuffer(shared, dtype="<u4")
            ns = int(arr[0])
            r = (arr[1:1 + ns].astype(np.uint64), arr[1 + ns:].astype(np.uint64))
        _SPLIT[shared] = r
    return r


def build(text: bytes, shared: bytes = b"") -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic = split_shared(shared)
    dbytes = (len(dic) + 7) // 8
    size = (total - dbytes - 1) * 8
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    k = int(round(math.log(2) * size / n))
    k = max(1, min(4, k))
    bits = np.zeros(size, dtype=bool)
    for c in CONSTANTS[:k]:
        pos = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_Q = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    t = _Q.get(shared)
    if t is None:
        s, d = split_shared(shared)
        dbytes = (len(d) + 7) // 8
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        t = (frozenset(s.tolist()), {c: i for i, c in enumerate(d.tolist())},
             dbytes, (total - dbytes - 1) * 8)
        _Q[shared] = t
    stop, dic, dbytes, size = t
    k = summary[0]
    base = 1 + dbytes
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for c in CONSTANTS[:k]:
            p = (((code * c) % (1 << 64)) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END