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


DMAX = 30000
LOW = 0.06


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = grams[counts >= hi]
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        order = np.argsort(-mc, kind="stable")[:DMAX]
        mg = mg[order]
    mg = np.sort(mg)
    head = np.array([len(stop)], dtype="<u4")
    return np.concatenate([head, stop.astype("<u4"), mg.astype("<u4")]).astype("<u4").tobytes()


def _parse(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    if len(arr) == 0:
        return arr, arr
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    codes = codes_of(text)
    stop, dic = _parse(shared)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbytes = (len(dic) + 7) // 8
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        ind = dic[at] == codes
        dbits[at[ind]] = True
        codes = codes[~ind]
    head = np.packbits(dbits, bitorder="little").tobytes()
    size = (total - dbytes) * 8
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, d = _parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {g: i for i, g in enumerate(d.tolist())}, (len(d) + 7) // 8)
    stop, dic, dbytes = _STOP_SETS[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - dbytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END