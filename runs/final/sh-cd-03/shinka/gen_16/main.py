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


LOW = 0.25
DMAX = 34000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= hi])
    mid = (counts < hi) & (counts >= math.ceil(LOW * len(sampled)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    dic = np.sort(mg)
    return (np.array([len(stop)], dtype="<u4").tobytes() + stop.astype("<u4").tobytes()
            + dic.astype("<u4").tobytes())


def _parse(shared):
    if not shared:
        e = np.zeros(0, dtype=np.uint64)
        return e, e
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    arr = np.frombuffer(shared[4:], dtype="<u4").astype(np.uint64)
    return arr[:ns], arr[ns:]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), None
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic = _parse(shared)
    dbytes = (len(dic) + 7) // 8
    size = (total - dbytes) * 8
    codes = np.unique(codes_of(text))
    m, _ = _member(stop, codes)
    codes = codes[~m]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    m, at = _member(dic, codes)
    if at is not None:
        dbits[at[m].astype(np.int64)] = True
    codes = codes[~m]
    bits = np.zeros(size, dtype=bool)
    h = codes * np.uint64(CONSTANTS[0])
    bits[((h >> np.uint64(32)) % np.uint64(size)).astype(np.int64)] = True
>>>>>>> REPLACE
<<<<<<< SEARCH
        position = (h & 0xFFFFFFFF) % size
        if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
=======
    return True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, d = _parse(shared)
        dbytes = (len(d) + 7) // 8
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {g: i for i, g in enumerate(d.tolist())},
                              dbytes, (total - dbytes) * 8)
    stop, dic, dbytes, size = _STOP_SETS[shared]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        h = (code * CONSTANTS[0]) % (1 << 64)
        position = (h >> 32) % size
        if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
            return False
        position = (h & 0xFFFFFFFF) % size
        if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END