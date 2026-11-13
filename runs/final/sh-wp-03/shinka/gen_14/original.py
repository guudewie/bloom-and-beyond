# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.18
MAXF = 16000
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
    keep = counts >= math.ceil(THRESHOLD * len(sampled))
    g, c = grams[keep], counts[keep]
    if len(g) > MAXF:
        g = g[np.argsort(-c, kind="stable")[:MAXF]]
    return np.sort(g).astype("<u8").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    stop = np.frombuffer(shared, dtype="<u8")
    m = len(stop)
    eb = (m + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb) * 8
    codes = codes_of(text)
    exact = np.zeros(eb * 8, dtype=bool)
    if m:
        at = np.minimum(np.searchsorted(stop, codes), m - 1)
        hit = stop[at] == codes
        exact[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = {c: i for i, c in enumerate(np.frombuffer(shared, dtype="<u8").tolist())}
    stop = _STOP_SETS[shared]
    eb = (len(stop) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[eb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END