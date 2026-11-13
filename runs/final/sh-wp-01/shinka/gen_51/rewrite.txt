# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
H = 0x9E3779B97F4A7C15


def grams(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


DICT_MIN = 0.38
STOP_MIN = 0.97
DICT_MAX = 26000
STOP3 = 0.50


def train(partitions) -> bytes:
    s4, s3 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(grams(text, 4)))
            s3.append(np.unique(grams(text, 3)))
    n = len(s4)
    g, c = np.unique(np.concatenate(s4), return_counts=True)
    keep = (c >= math.ceil(DICT_MIN * n)) & (c < math.ceil(STOP_MIN * n))
    g, c = g[keep], c[keep]
    if len(g) > DICT_MAX:
        g = g[np.argsort(-c, kind="stable")[:DICT_MAX]]
    g = np.sort(g)
    g3, c3 = np.unique(np.concatenate(s3), return_counts=True)
    stop3 = np.sort(g3[c3 >= math.ceil(STOP3 * n)])
    return (len(g).to_bytes(4, "little") + g.astype("<u4").tobytes()
            + stop3.astype("<u4").tobytes())


def _parse(shared):
    d = int.from_bytes(shared[:4], "little")
    dic = np.frombuffer(shared, dtype="<u4", count=d, offset=4)
    stop = np.frombuffer(shared, dtype="<u4", offset=4 + 4 * d)
    return dic, stop


def _sizes(shared, d):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (d + 7) // 8
    return dbytes, (total - dbytes) * 8


def _member(sorted_arr, vals):
    if len(sorted_arr) == 0 or len(vals) == 0:
        return np.zeros(len(vals), dtype=bool), None
    at = np.minimum(np.searchsorted(sorted_arr, vals), len(sorted_arr) - 1)
    return sorted_arr[at] == vals, at


def build(text: bytes, shared: bytes) -> bytes:
    dic, stop = _parse(shared)
    d = len(dic)
    dbytes, size = _sizes(shared, d)
    dic = dic.astype(np.uint64)
    stop = stop.astype(np.uint64)
    c4 = np.unique(grams(text, 4))
    dbits = np.zeros(dbytes * 8, dtype=bool)
    hit, at = _member(dic, c4)
    if at is not None:
        dbits[at[hit]] = True
    c3 = np.unique(grams(text, 3))
    st, _ = _member(stop, c3)
    c3 = c3[~st]
    bits = np.zeros(size, dtype=bool)
    if len(c3):
        p = ((c3 * np.uint64(H)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        dic, stop = _parse(shared)
        _CACHE[shared] = ({c: i for i, c in enumerate(dic.tolist())},
                          frozenset(stop.tolist()), _sizes(shared, len(dic)))
    dic, stop, (dbytes, size) = _CACHE[shared]
    L = len(query)
    for i in range(L - 3):
        idx = dic.get(int.from_bytes(query[i:i + 4], "little"))
        if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
            return False
    for i in range(L - 2):
        code = int.from_bytes(query[i:i + 3], "little")
        if code in stop:
            continue
        p = (((code * H) & 0xFFFFFFFFFFFFFFFF) >> 32) % size
        if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END