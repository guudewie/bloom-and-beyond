import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
V = 24000
HI = 0.995
C = 0x9E3779B97F4A7C15
E = 8000


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = counts >= math.ceil(HI * n)
    cand = np.where(~hi)[0]
    top = cand[np.argsort(-counts[cand], kind="stable")[:V]]
    stop = np.sort(grams[hi])
    voc = np.sort(grams[top])
    return np.concatenate([np.array([len(stop)], dtype=np.uint64), stop, voc]).astype("<u8").tobytes()


def _parse(shared):
    a = np.frombuffer(shared, dtype="<u8")
    k = int(a[0])
    return a[1:1 + k], a[1 + k:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared) - E
    stop, voc = _parse(shared)
    allc = codes_of(text)
    codes = np.unique(allc)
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
    if len(allc) > 4 and nv:
        a, b = allc[:-4], allc[4:]
        ia = np.minimum(np.searchsorted(voc, a), nv - 1); ib = np.minimum(np.searchsorted(voc, b), nv - 1)
        ok = (voc[ia] == a) & (voc[ib] == b)
        h = ((a[ok] * np.uint64(C)) ^ (b[ok] * np.uint64(0xC2B2AE3D27D4EB4F))) * np.uint64(C)
        pos = (h >> np.uint64(32)) % np.uint64(E)
        eb = np.zeros(E, dtype=bool); eb[pos.astype(np.int64)] = True
        bits = np.concatenate([bits, eb])
    else:
        bits = np.concatenate([bits, np.zeros(E, dtype=bool)])
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}
M64 = 1 << 64


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, voc = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()), {v: i for i, v in enumerate(voc.tolist())}, len(voc))
    stop, voc, nv = _CACHE[shared]
    size = _size(shared) - E
    m = size - nv
    for i in range(len(query) - 7):
        a = int.from_bytes(query[i:i + 4], "little"); b = int.from_bytes(query[i + 4:i + 8], "little")
        if a in voc and b in voc:
            h = (((a * C) % M64) ^ ((b * 0xC2B2AE3D27D4EB4F) % M64)) * C % M64
            p = size + (h >> 32) % E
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
