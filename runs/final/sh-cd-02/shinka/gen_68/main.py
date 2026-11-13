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


DICT_M = 16000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(THRESHOLD * len(sampled))
    stop = grams[counts >= thr]
    rest = grams[counts < thr]
    rc = counts[counts < thr]
    order = np.argsort(-rc, kind="stable")[:DICT_M]
    dic = np.sort(rest[order])
    head = np.array([len(stop), len(dic)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


def _parse(shared):
    if len(shared) < 8:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns, nd = np.frombuffer(shared[:8], dtype="<u4")
    ns, nd = int(ns), int(nd)
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd], dtype="<u4").astype(np.uint64)
    return stop, dic


def _sizes(shared, nd):
    dbytes = (nd + 7) // 8
    size = (BUDGET_BYTES - 1 - dbytes - math.ceil(len(shared) / PARTITIONS)) * 8
    return dbytes, size


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _parse(shared)
    dbytes, size = _sizes(shared, len(dic))
    allc = codes_of(text)
    codes = np.unique(allc)
    six = np.zeros(0, dtype=np.uint64)
    if len(stop) and len(allc) >= 2:
        at = np.minimum(np.searchsorted(stop, allc), len(stop) - 1)
        ins = stop[at] == allc
        idx = np.nonzero(ins[:-1] & ins[1:])[0]
        if len(idx):
            six = np.unique(allc[idx] | (allc[idx + 1] << np.uint64(8)) | np.uint64(1 << 62))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    codes = np.concatenate([codes, six])
    n = max(len(codes), 1)
    best, k = 2.0, 1
    for kk in range(1, len(CONSTANTS) + 1):
        fp = (1 - math.exp(-kk * n / size)) ** kk
        if fp < best:
            best, k = fp, kk
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> parsed structures, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        stop, dic = _parse(shared)
        dbytes, size = _sizes(shared, len(dic))
        _STOP_SETS[shared] = (frozenset(stop.tolist()),
                              {c: i for i, c in enumerate(dic.tolist())}, dbytes, size)
    stop, dmap, dbytes, size = _STOP_SETS[shared]
    k = summary[0]
    off = 1 + dbytes
    for i in range(len(query) - 4):
        if (int.from_bytes(query[i:i + 4], "little") in stop
                and int.from_bytes(query[i + 1:i + 5], "little") in stop):
            code = int.from_bytes(query[i:i + 5], "little") | (1 << 62)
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