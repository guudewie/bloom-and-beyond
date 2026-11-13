# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.97
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


MID_CAP = 24000
MID_LOW = 0.22


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= hi])
    sel = (counts < hi) & (counts >= MID_LOW * len(sampled))
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = np.sort(mg[order])
    mid_count = (len(mid) // 8) * 8
    mid = mid[:mid_count]
    head = np.array([len(stop), len(mid)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()


def _parse(shared):
    ns, nm = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    mid = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nm], dtype="<u4").astype(np.uint64)
    return stop, mid


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = _parse(shared)
    midbytes = len(mid) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - midbytes) * 8
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits = np.zeros(len(mid), dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        midbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> parsed structures, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        stop, mid = _parse(shared)
        _STOP_SETS[shared] = (frozenset(stop.tolist()),
                              {c: i for i, c in enumerate(mid.tolist())}, len(mid) // 8)
    stop, mid, midbytes = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - midbytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[midbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END