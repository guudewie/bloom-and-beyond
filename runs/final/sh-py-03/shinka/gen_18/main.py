# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.3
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
    sampled = [np.unique(codes_of(text)).astype(np.uint32)
               for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u4").tobytes()


def _sizes(shared):
    d = len(shared) // 4
    dbytes = (d + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    return d, dbytes, (total - dbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    d, dbytes, size = _sizes(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    c4 = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    dbits = np.zeros(dbytes * 8, dtype=bool)
    s = np.zeros(len(c4), dtype=bool)
    if len(stop) and len(c4):
        at = np.minimum(np.searchsorted(stop, c4), len(stop) - 1)
        s = stop[at] == c4
        dbits[at[s]] = True
    w5 = max(len(c4) - 1, 0)
    if w5:
        c5 = c4[:w5] | (buf[4:4 + w5].astype(np.uint64) << np.uint64(32))
        keep = ~(s[:w5] & s[1:w5 + 1])
        codes = np.unique(c5[keep])
    else:
        codes = np.zeros(0, dtype=np.uint64)
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = {c: i for i, c in
                              enumerate(np.frombuffer(shared, dtype="<u4").tolist())}
    stop = _STOP_SETS[shared]
    d, dbytes, size = _sizes(shared)
    flags = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        idx = stop.get(code)
        flags.append(idx is not None)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    for i in range(len(query) - 4):
        if flags[i] and flags[i + 1]:
            continue
        code = int.from_bytes(query[i:i + 5], "little")
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END