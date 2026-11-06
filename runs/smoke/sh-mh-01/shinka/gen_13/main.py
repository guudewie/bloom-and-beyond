# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
W = 3
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    h = codes * np.uint64(C1)
    h ^= h >> np.uint64(29)
    h = h * np.uint64(C2)
    h ^= h >> np.uint64(32)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        h[stop[at] == codes] = np.uint64(MASK)
    bits = np.zeros(size, dtype=bool)
    if len(h) >= W:
        n = len(h) - W + 1
        m = h[0:n]
        for j in range(1, W):
            m = np.minimum(m, h[j:j + n])
        m = m[m != np.uint64(MASK)]
        positions = m % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}


def _hash(code: int) -> int:
    h = (code * C1) & MASK
    h ^= h >> 29
    h = (h * C2) & MASK
    h ^= h >> 32
    return h


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N + W - 1:
        return True
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    hs = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        hs.append(MASK if code in stop else _hash(code))
    for i in range(len(hs) - W + 1):
        m = min(hs[i:i + W])
        if m == MASK:
            continue
        position = m % size
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
