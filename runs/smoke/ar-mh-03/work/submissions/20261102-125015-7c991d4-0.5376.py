import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 3
N = 4
K = 1
THRESHOLD = 0.97
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes, N=N) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


NG = 16000
NG6 = 4500
NG12 = 1500
M12 = 0x9E3779B97F4A7C15


def h12(data):
    w = len(data) - 11
    if w <= 0:
        return np.zeros(0, dtype=np.uint64)
    return (codes_of(data, 8)[:w] * np.uint64(M12)) ^ codes_of(data, 4)[8:8 + w]

STEP6 = 25


def split(shared):
    a = np.frombuffer(shared, dtype="<u8")
    n = int(a[0])
    return a[1:1 + n], a[1 + n:]


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    s12 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP6 == 0:
            s6.append(np.unique(codes_of(text, 8)))
            s12.append(np.unique(h12(text)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    ok = counts < math.ceil(THRESHOLD * len(sampled))
    stop = grams[~ok]
    grams, counts = grams[ok], counts[ok]
    top = np.argsort(-counts, kind="stable")[:NG]
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    top6 = np.argsort(-c6, kind="stable")[:NG6]
    g12, c12 = np.unique(np.concatenate(s12), return_counts=True)
    top12 = np.argsort(-c12, kind="stable")[:NG12]
    ex = np.unique(np.concatenate([grams[top], g6[top6], g12[top12]]))
    return np.concatenate([np.array([len(stop)], dtype="<u8"), stop, ex]).astype("<u8").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stop, ex = split(shared)
    codes = np.unique(codes_of(text))
    codes = codes[stop[np.minimum(np.searchsorted(stop, codes), len(stop) - 1)] != codes]
    at = np.minimum(np.searchsorted(ex, codes), len(ex) - 1)
    isex = ex[at] == codes
    bits = np.zeros(size, dtype=bool)
    bits[at[isex]] = True
    for c6 in (np.unique(codes_of(text, 8)), np.unique(h12(text))):
        a6 = np.minimum(np.searchsorted(ex, c6), len(ex) - 1)
        bits[a6[ex[a6] == c6]] = True
    rest = codes[~isex]
    m = size - len(ex)
    pos = ((rest * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(m)
    bits[len(ex) + pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        stop, ex = split(shared)
        _C[shared] = (set(stop.tolist()), {v: i for i, v in enumerate(ex.tolist())}, len(ex))
    stop, idx, ne = _C[shared]
    m = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - ne
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        p = idx.get(code)
        if p is None:
            p = ne + (((code * CONSTANTS[0]) % (1 << 64)) >> 32) % m
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    for i in range(len(query) - 7):
        p = idx.get(int.from_bytes(query[i:i + 8], "little"))
        if p is not None and not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    for i in range(len(query) - 11):
        h = (((int.from_bytes(query[i:i + 8], "little") * M12) % (1 << 64)) ^ int.from_bytes(query[i + 8:i + 12], "little"))
        p = idx.get(h)
        if p is not None and not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
