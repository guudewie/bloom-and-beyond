# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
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
    c = np.uint64(CONSTANTS[0])
    full = codes_of(text)
    pr = full * c
    if len(stop):
        at = np.minimum(np.searchsorted(stop, full), len(stop) - 1)
        pr[stop[at] == full] = np.uint64(0xFFFFFFFFFFFFFFFF)
    if len(full) >= 2:
        sel = np.where(pr[:-1] <= pr[1:], full[:-1], full[1:])
    else:
        sel = full
    sel = np.unique(sel)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, sel), len(stop) - 1)
        sel = sel[stop[at] != sel]
    bits = np.zeros(size, dtype=bool)
    positions = ((sel * c) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    # also whole-gram info is not stored; 4-byte queries handled via minimizer of single gram impossible
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    M = (1 << 64) - 1
    cst = CONSTANTS[0]
    codes = [int.from_bytes(query[i:i + N], "little") for i in range(len(query) - N + 1)]
    if len(codes) < 2:
        return True
    pr = [M if x in stop else (x * cst) & M for x in codes]
    for i in range(len(codes) - 1):
        code = codes[i] if pr[i] <= pr[i + 1] else codes[i + 1]
        if code in stop:
            continue
        position = (((code * cst) & M) >> 32) % size
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END