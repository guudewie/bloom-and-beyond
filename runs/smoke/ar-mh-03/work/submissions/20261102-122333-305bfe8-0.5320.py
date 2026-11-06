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


NG = 15000
NG6 = {6: 3000, 8: 4000}
STEP6 = 25
LONG = (6, 8)


def split(shared):
    a = np.frombuffer(shared, dtype="<u8")
    n = int(a[0])
    return a[1:1 + n], a[1 + n:]


def train(partitions) -> bytes:
    sampled = []
    s6 = {L: [] for L in LONG}
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP6 == 0:
            for L in LONG:
                s6[L].append(np.unique(codes_of(text, L)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    ok = counts < math.ceil(THRESHOLD * len(sampled))
    stop = grams[~ok]
    grams, counts = grams[ok], counts[ok]
    top = np.argsort(-counts, kind="stable")[:NG]
    parts = [grams[top]]
    for L in LONG:
        g6, c6 = np.unique(np.concatenate(s6[L]), return_counts=True)
        s6[L] = None
        parts.append(g6[np.argsort(-c6, kind="stable")[:NG6[L]]])
    ex = np.unique(np.concatenate(parts))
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
    for L in LONG:
        c6 = np.unique(codes_of(text, L))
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
    for L in LONG:
        for i in range(len(query) - L + 1):
            p = idx.get(int.from_bytes(query[i:i + L], "little"))
            if p is not None and not (summary[p >> 3] >> (p & 7)) & 1:
                return False
    return True
