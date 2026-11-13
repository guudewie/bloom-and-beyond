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


LOW = 0.15
MAXC = 20000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = grams[counts >= math.ceil(THRESHOLD * n)]
    m = (counts < math.ceil(THRESHOLD * n)) & (counts >= LOW * n)
    cg, cc = grams[m], counts[m]
    order = np.argsort(-cc, kind="stable")[:MAXC]
    common = np.sort(cg[order])
    head = np.array([len(stop)], dtype=np.uint64)
    return np.concatenate([head, stop, common]).astype("<u4").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    if len(arr) == 0:
        return arr, arr
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, common = _split(shared)
    cbytes = (len(common) + 7) // 8
    size = (total - cbytes) * 8
    codes = np.unique(codes_of(text))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    inc, at = _member(common, codes)
    cbits = np.zeros(cbytes * 8, dtype=bool)
    cbits[at[inc]] = True
    codes = codes[~inc]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(cbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, c = _split(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {g: i for i, g in enumerate(c.tolist())},
                              (len(c) + 7) // 8)
    stop, cmap, cbytes = _STOP_SETS[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - cbytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = cmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[cbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END