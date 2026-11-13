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


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    codes = codes_of(text)
    rank = codes * np.uint64(RANK_C)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        rank[stop[at] == codes] = np.uint64(MAXR)
    n = len(codes)
    if n >= W:
        nw = n - W + 1
        m = rank[0:nw].copy()
        for j in range(1, W):
            m = np.minimum(m, rank[j:j + nw])
        mask = np.zeros(n, dtype=bool)
        for j in range(W):
            mask[j:j + nw] |= (rank[j:j + nw] == m) & (m != np.uint64(MAXR))
        codes = np.unique(codes[mask])
    else:
        codes = codes[:0]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


W = 3
RANK_C = 0xD6E8FEB86659FD93
MAXR = (1 << 64) - 1


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    ng = len(query) - N + 1
    if ng < W:
        return True
    codes = [int.from_bytes(query[i:i + N], "little") for i in range(ng)]
    ranks = [MAXR if c in stop else (c * RANK_C) % (1 << 64) for c in codes]
    chosen = set()
    for i in range(ng - W + 1):
        win = ranks[i:i + W]
        mn = min(win)
        if mn == MAXR:
            continue
        chosen.add(codes[i + win.index(mn)])
    for code in chosen:
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END