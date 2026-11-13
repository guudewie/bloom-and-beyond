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
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT = 6000
EXACT_BYTES = DICT // 8


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop])
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:DICT]
    dic = np.sort(rg[order])
    if len(dic) < DICT:
        dic = np.concatenate([dic, np.full(DICT - len(dic), np.uint64(0xFFFFFFFFFFFF))])
        dic = np.sort(dic)
    header = np.array([len(stop)], dtype="<u8")
    return np.concatenate([header, stop, dic]).astype("<u8").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - EXACT_BYTES) * 8
    codes = np.unique(codes_of(text))
    stop, dic = _split(shared)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    exact = np.zeros(DICT, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        exact[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        stop, dic = _split(shared)
        _STOP_SETS[shared] = (frozenset(stop.tolist()),
                              {g: i for i, g in enumerate(dic.tolist())})
    stop, dic = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - EXACT_BYTES) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[EXACT_BYTES + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END