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


M_EXPLICIT = 6000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop])
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:M_EXPLICIT]
    expl = np.sort(rg[order])
    head = np.array([len(stop), len(expl)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + expl.astype("<u4").tobytes()


def _parse(shared):
    if len(shared) < 8:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns, ne = np.frombuffer(shared[:8], dtype="<u4")
    a = np.frombuffer(shared[8:], dtype="<u4").astype(np.uint64)
    return a[:ns], a[ns:ns + ne]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, expl = _parse(shared)
    ebytes = (len(expl) + 7) // 8
    size = (total - ebytes) * 8
    codes = np.unique(codes_of(text))
    m, _ = _member(stop, codes)
    codes = codes[~m]
    m, at = _member(expl, codes)
    ebits = np.zeros(ebytes * 8, dtype=bool)
    ebits[at[m]] = True
    codes = codes[~m]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(ebits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        stop, expl = _parse(shared)
        _STOP_SETS[shared] = (frozenset(stop.tolist()),
                              {c: i for i, c in enumerate(expl.tolist())},
                              (len(expl) + 7) // 8)
    stop, expl, ebytes = _STOP_SETS[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - ebytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = expl.get(code)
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