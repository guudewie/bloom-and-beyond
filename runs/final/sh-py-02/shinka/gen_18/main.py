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


M = 24576
FREQ = 0.25


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    keep = counts >= math.ceil(FREQ * len(sampled))
    grams, counts = grams[keep], counts[keep]
    order = np.argsort(-counts, kind="stable")[:M]
    return np.sort(grams[order]).astype("<u4").tobytes()


def _sizes(shared):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    nd = len(shared) // 4
    mb = (nd + 7) // 8
    return nd, mb, (total - mb) * 8


def build(text: bytes, shared: bytes) -> bytes:
    nd, mb, size = _sizes(shared)
    all4 = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(stop) and len(all4):
        at = np.minimum(np.searchsorted(stop, all4), len(stop) - 1)
        hit = stop[at] == all4
        dbits[at[hit]] = True
    else:
        hit = np.zeros(len(all4), dtype=bool)
    codes = np.zeros(0, dtype=np.uint64)
    if len(all4) >= 2:
        buf = np.frombuffer(text, dtype=np.uint8)
        c5 = all4[:-1] | (buf[4:4 + len(all4) - 1].astype(np.uint64) << np.uint64(32))
        sel = ~hit[:-1] | ~hit[1:]
        codes = np.unique(c5[sel])
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = {c: i for i, c in enumerate(np.frombuffer(shared, dtype="<u4").tolist())}
    stop = _STOP_SETS[shared]
    nd, mb, size = _sizes(shared)
    n4 = len(query) - N + 1
    nondict = []
    for i in range(n4):
        code = int.from_bytes(query[i:i + N], "little")
        idx = stop.get(code)
        nondict.append(idx is None)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    for i in range(n4 - 1):
        if not (nondict[i] or nondict[i + 1]):
            continue
        code = int.from_bytes(query[i:i + 5], "little")
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[mb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END