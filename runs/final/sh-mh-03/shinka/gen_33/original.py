# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.95
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


EXACT = 22000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:EXACT]
    exact = np.sort(g2[order])
    head = np.array([len(stop), len(exact)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + exact.astype("<u4").tobytes()


def _parse(shared):
    head = np.frombuffer(shared[:8], dtype="<u4")
    ns, ne = int(head[0]), int(head[1])
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    exact = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * ne], dtype="<u4").astype(np.uint64)
    return stop, exact


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact = _parse(shared)
    ebytes = (len(exact) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - ebytes) * 8
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    ebits = np.zeros(ebytes * 8, dtype=bool)
    if len(exact) and len(codes):
        at = np.minimum(np.searchsorted(exact, codes), len(exact) - 1)
        hit = exact[at] == codes
        ebits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(ebits, bitorder="little").tobytes() + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, e = _parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(e.tolist())}, (len(e) + 7) // 8)
    stop, emap, ebytes = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - ebytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = emap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[ebytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END