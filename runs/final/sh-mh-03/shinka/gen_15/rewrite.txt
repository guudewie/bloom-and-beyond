# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT_SIZE = 14000
DICT_BYTES = DICT_SIZE // 8


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(THRESHOLD * len(sampled))
    stop = grams[counts >= thr]
    rest = counts < thr
    rg, rc = grams[rest], counts[rest]
    order = np.argsort(-rc, kind="stable")[:DICT_SIZE]
    dic = np.sort(rg[order])
    if len(dic) < DICT_SIZE:
        dic = np.concatenate([dic, np.full(DICT_SIZE - len(dic), 0xFFFFFFFF, dtype=np.uint64)])
    return (len(stop).to_bytes(4, "little") + stop.astype("<u4").tobytes()
            + dic.astype("<u4").tobytes())


def _parse(shared):
    ns = int.from_bytes(shared[:4], "little")
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    dic = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, dic


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT_BYTES) * 8
    allc = codes_of(text)
    stop, dic = _parse(shared)
    codes = np.unique(allc)
    m, _ = _member(stop, codes)
    codes = codes[~m]
    dm, at = _member(dic, codes)
    dbits = np.zeros(DICT_SIZE, dtype=bool)
    dbits[at[dm]] = True
    codes = codes[~dm]
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    # pair keys: gram at p and gram at p+4, only when first gram not stop/dict
    if len(allc) > 4:
        a = allc[:-4]
        b = allc[4:]
        keys = np.unique((a << np.uint64(32)) | b)
        first = keys >> np.uint64(32)
        ms, _ = _member(stop, first)
        md, _ = _member(dic, first)
        keys = keys[~(ms | md)]
        pos = ((keys * np.uint64(C2)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d = _parse(shared)
        dmap = {}
        for i, c in enumerate(d.tolist()):
            dmap.setdefault(c, i)
        _CACHE[shared] = (frozenset(s.tolist()), dmap)
    stop, dmap = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT_BYTES) * 8
    n = len(query) - N + 1
    if n <= 0:
        return True
    codes = [int.from_bytes(query[i:i + N], "little") for i in range(n)]
    for i in range(n):
        code = codes[i]
        if code in stop:
            continue
        j = dmap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        else:
            p = (((code * C1) & M64) >> 32) % size
            if not (summary[DICT_BYTES + (p >> 3)] >> (p & 7)) & 1:
                return False
        if i + 4 < n:
            key = (code << 32) | codes[i + 4]
            p = (((key * C2) & M64) >> 32) % size
            if not (summary[DICT_BYTES + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END