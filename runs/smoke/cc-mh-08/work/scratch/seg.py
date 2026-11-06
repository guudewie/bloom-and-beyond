import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
import os
S = int(os.environ.get('S','2'))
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
    size = ((BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8) // S
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    n = len(codes); L = -(-n // S)
    out = []
    for k in range(S):
        c = codes[k * L:(k + 1) * L + 32]
        if len(stop) and len(c):
            at = np.minimum(np.searchsorted(stop, c), len(stop) - 1)
            c = c[stop[at] != c]
        bits = np.zeros(size, dtype=bool)
        positions = ((c * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
        out.append(np.packbits(bits, bitorder="little").tobytes())
    return b"".join(out)


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    size = ((BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8) // S
    bs = size // 8
    pos = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        pos.append((((code * CONSTANTS[0]) % (1 << 64)) >> 32) % size)
    for k in range(S):
        base = k * ((size + 7) // 8)
        if all((summary[base + (p >> 3)] >> (p & 7)) & 1 for p in pos):
            return True
    return False
