import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
W = 2
THRESHOLD = 0.97
M64 = (1 << 64) - 1
MAXR = M64


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _mix(x):
    x = x * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(32)
    return x


def _pmix(x):
    x = (x * 0x9E3779B97F4A7C15) & M64
    x ^= x >> 29
    x = (x * 0xBF58476D1CE4E5B9) & M64
    x ^= x >> 32
    return x


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8").tobytes()


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    stop = np.frombuffer(shared, dtype="<u8")
    codes = codes_of(text)
    h = _mix(codes)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        h[stop[at] == codes] = np.uint64(MAXR)
    n = len(h) - W + 1
    bits = np.zeros(size, dtype=bool)
    if n > 0:
        m = h[:n].copy()
        for j in range(1, W):
            m = np.minimum(m, h[j:j + n])
        m = np.unique(m)
        m = m[m != np.uint64(MAXR)]
        bits[(m % np.uint64(size)).astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP:
        _STOP[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP[shared]
    size = _size(shared)
    n = len(query) - N + 1
    if n < W:
        return True
    h = []
    for i in range(n):
        c = int.from_bytes(query[i:i + N], "little")
        h.append(MAXR if c in stop else _pmix(c))
    for i in range(n - W + 1):
        m = min(h[i:i + W])
        if m == MAXR:
            continue
        p = m % size
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
