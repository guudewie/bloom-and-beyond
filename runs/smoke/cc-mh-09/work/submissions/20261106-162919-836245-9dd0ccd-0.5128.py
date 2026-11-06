import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
V = 22000
HI = 0.995
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


V5 = 6000


def codes5(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 4, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(5):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def train(partitions) -> bytes:
    sampled = []
    s5 = []
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(t)))
            s5.append(np.unique(codes5(t)))
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    top5 = np.sort(g5[np.argsort(-c5, kind="stable")[:V5]])
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = counts >= math.ceil(HI * n)
    cand = np.where(~hi)[0]
    top = cand[np.argsort(-counts[cand], kind="stable")[:V]]
    stop = np.sort(grams[hi])
    voc = np.sort(grams[top])
    return np.concatenate([np.array([len(stop), len(voc)], dtype=np.uint64), stop, voc, top5]).astype("<u8").tobytes()


def _parse(shared):
    a = np.frombuffer(shared, dtype="<u8")
    k = int(a[0]); kv = int(a[1])
    return a[2:2 + k], a[2 + k:2 + k + kv], a[2 + k + kv:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, voc, v5 = _parse(shared)
    size = _size(shared) - len(v5)
    codes = np.unique(codes_of(text))
    bits = np.zeros(size, dtype=bool)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nv = len(voc)
    at = np.minimum(np.searchsorted(voc, codes), max(nv - 1, 0))
    inv = (voc[at] == codes) if nv else np.zeros(len(codes), bool)
    bits[at[inv]] = True
    rest = codes[~inv]
    m = size - nv
    pos = ((rest * np.uint64(C)) >> np.uint64(32)) % np.uint64(m)
    bits[nv + pos.astype(np.int64)] = True
    c5 = np.unique(codes5(text))
    at5 = np.minimum(np.searchsorted(v5, c5), len(v5) - 1)
    b5 = np.zeros(len(v5), dtype=bool)
    b5[at5[v5[at5] == c5]] = True
    return np.packbits(np.concatenate([bits, b5]), bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, voc, v5 = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()), {v: i for i, v in enumerate(voc.tolist())}, len(voc), {v: i for i, v in enumerate(v5.tolist())})
    stop, voc, nv, v5 = _CACHE[shared]
    size = _size(shared) - len(v5)
    m = size - nv
    for i in range(len(query) - 4):
        q = int.from_bytes(query[i:i + 5], "little")
        if q in v5:
            p = size + v5[q]
            if not (summary[p >> 3] >> (p & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        if code in voc:
            p = voc[code]
        else:
            p = nv + (((code * C) % (1 << 64)) >> 32) % m
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
