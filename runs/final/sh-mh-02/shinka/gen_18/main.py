# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.7
DICT = 24000
EXACT_BYTES = DICT // 8
C1 = 0x9E3779B97F4A7C15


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
    thr = math.ceil(THRESHOLD * len(sampled))
    stopmask = counts >= thr
    stop = np.sort(grams[stopmask])
    rg, rc = grams[~stopmask], counts[~stopmask]
    order = np.argsort(-rc, kind="stable")[:DICT]
    dic = np.sort(rg[order])
    if len(dic) < DICT:
        dic = np.concatenate([dic, np.full(DICT - len(dic), np.uint64(0xFFFFFFFF), dtype=np.uint64)])
        dic = np.sort(dic)
    head = np.array([len(stop)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes())


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - EXACT_BYTES) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _split(shared)
    size = _size(shared)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    exact = np.zeros(DICT, dtype=bool)
    if len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        exact[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _split(shared)
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())}, _size(shared))
        _CACHE[shared] = c
    stop, dic, size = c
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[EXACT_BYTES + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END