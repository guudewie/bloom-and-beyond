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


NG = 44000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    ok = counts < math.ceil(THRESHOLD * len(sampled))
    grams, counts = grams[ok], counts[ok]
    top = np.argsort(-counts, kind="stable")[:NG]
    return np.sort(grams[top]).astype("<u8").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = np.unique(codes_of(text))
    g = np.frombuffer(shared, dtype="<u8")
    at = np.minimum(np.searchsorted(g, codes), len(g) - 1)
    at = at[g[at] == codes]
    bits = np.zeros(size, dtype=bool)
    bits[at] = True
    return np.packbits(bits, bitorder="little").tobytes()


_IDX = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _IDX:
        _IDX[shared] = {v: i for i, v in enumerate(np.frombuffer(shared, dtype="<u8").tolist())}
    idx = _IDX[shared]
    for i in range(len(query) - N + 1):
        p = idx.get(int.from_bytes(query[i:i + N], "little"))
        if p is not None and not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
