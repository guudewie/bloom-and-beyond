import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
V1 = 24000
V2 = 64000
SPLIT = 24000
G2 = 8
G = 3
HI = 0.98
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    n = len(sampled)
    allg = np.concatenate(sampled)
    pidx = np.repeat(np.arange(n), [len(s) for s in sampled])
    grams, inv, counts = np.unique(allg, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(1)
    k1 = np.full(len(grams), n + 1, dtype=np.int64)
    k2 = np.full(len(grams), n + 1, dtype=np.int64)
    np.minimum.at(k1, inv, rng.permutation(n)[pidx])
    np.minimum.at(k2, inv, rng.permutation(n)[pidx])
    k3 = np.full(len(grams), n + 1, dtype=np.int64)
    np.minimum.at(k3, inv, rng.permutation(n)[pidx])
    hi = counts >= math.ceil(HI * n)
    cand = np.where(~hi)[0]
    order = cand[np.argsort(-counts[cand], kind="stable")]
    t1 = order[:V1]
    t2 = order[V1:V1 + V2]
    t2 = t2[np.lexsort((k3[t2], k2[t2], k1[t2]))]
    stop = np.sort(grams[hi])
    voc = np.sort(grams[t1])
    return np.concatenate([np.array([len(stop), len(voc)], dtype=np.uint64), stop, voc, grams[t2]]).astype("<u8").tobytes()


def _parse(shared):
    a = np.frombuffer(shared, dtype="<u8")
    k = int(a[0]); kv = int(a[1])
    return a[2:2 + k], a[2 + k:2 + k + kv], a[2 + k + kv:]


def _bk(i):
    return np.where(i < SPLIT, i // G, SPLIT // G + (i - SPLIT) // G2)


def _bk1(i):
    return i // G if i < SPLIT else SPLIT // G + (i - SPLIT) // G2


def _nb(n):
    return (min(n, SPLIT) + G - 1) // G + (max(n - SPLIT, 0) + G2 - 1) // G2


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def _lookup(sorted_arr, codes):
    if not len(sorted_arr):
        return np.zeros(len(codes), np.int64), np.zeros(len(codes), bool)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return at, sorted_arr[at] == codes


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    stop, voc, t2 = _parse(shared)
    n1 = len(voc)
    nb = _nb(len(t2))
    m = size - n1 - nb
    codes = np.unique(codes_of(text))
    _, s = _lookup(stop, codes)
    codes = codes[~s]
    bits = np.zeros(size, dtype=bool)
    at, ok = _lookup(voc, codes)
    bits[at[ok]] = True
    codes = codes[~ok]
    o = np.argsort(t2, kind="stable")
    at, ok = _lookup(t2[o], codes)
    bits[n1 + _bk(o[at[ok]])] = True
    rest = codes[~ok]
    pos = ((rest * np.uint64(C)) >> np.uint64(32)) % np.uint64(m)
    bits[n1 + nb + pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, voc, t2 = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()), {v: i for i, v in enumerate(voc.tolist())},
                          {v: i for i, v in enumerate(t2.tolist())}, len(voc), _nb(len(t2)))
    stop, voc, t2, n1, nb = _CACHE[shared]
    m = _size(shared) - n1 - nb
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        if code in voc:
            p = voc[code]
        elif code in t2:
            p = n1 + _bk1(t2[code])
        else:
            p = n1 + nb + (((code * C) % (1 << 64)) >> 32) % m
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
