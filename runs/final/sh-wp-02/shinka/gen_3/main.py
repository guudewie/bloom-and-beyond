# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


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


W = 3
MAXH = (1 << 64) - 1
C0 = CONSTANTS[0]


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = codes_of(text)
    bits = np.zeros(size, dtype=bool)
    if len(codes) >= W:
        h = codes * np.uint64(C0)
        stop = np.frombuffer(shared, dtype="<u8")
        if len(stop):
            at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
            h[stop[at] == codes] = np.uint64(MAXH)
        n = len(h) - W + 1
        m = h[:n].copy()
        for j in range(1, W):
            m = np.minimum(m, h[j:j + n])
        m = np.unique(m)
        m = m[m != np.uint64(MAXH)]
        positions = (m >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    hs = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        hs.append(MAXH if code in stop else (code * C0) & MAXH)
    seen = set()
    for j in range(len(hs) - W + 1):
        mn = min(hs[j:j + W])
        if mn == MAXH or mn in seen:
            continue
        seen.add(mn)
        position = (mn >> 32) % size
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END