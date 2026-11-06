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
SAMP = 3
C_SAMP = 0x9E3779B97F4A7C15
C_POS = 0xD6E8FEB86659FD93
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
    bits = np.zeros(size, dtype=bool)
    isstop = np.zeros(len(codes), dtype=bool)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        isstop = stop[at] == codes
    w6 = len(codes) - 2
    if w6 > 0:
        buf = np.frombuffer(text, dtype=np.uint8)
        c6 = np.zeros(w6, dtype=np.uint64)
        for j in range(6):
            c6 |= buf[j:j + w6].astype(np.uint64) << np.uint64(8 * j)
        m = isstop[:w6] & isstop[1:w6 + 1] & isstop[2:w6 + 2]
        c6 = c6[m]
        samp = ((c6 * np.uint64(C_SAMP)) >> np.uint64(40)) % np.uint64(SAMP) == 0
        c6 = c6[samp]
        p6 = ((c6 * np.uint64(C_POS)) >> np.uint64(32)) % np.uint64(size)
        bits[p6.astype(np.int64)] = True
    codes = codes[~isstop]
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    flags = []
    for i in range(len(query) - N + 1):
        flags.append(int.from_bytes(query[i:i + N], "little") in stop)
    for i in range(len(query) - 5):
        if flags[i] and flags[i + 1] and flags[i + 2]:
            c6 = int.from_bytes(query[i:i + 6], "little")
            if (((c6 * C_SAMP) % (1 << 64)) >> 40) % SAMP == 0:
                position = (((c6 * C_POS) % (1 << 64)) >> 32) % size
                if not (summary[position >> 3] >> (position & 7)) & 1:
                    return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if flags[i]:
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END