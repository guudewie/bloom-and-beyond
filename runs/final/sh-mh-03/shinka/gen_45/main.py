# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.995
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
        0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)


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
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))]
    sel = (counts < math.ceil(THRESHOLD * len(sampled))) & (counts >= math.ceil(MIDT * len(sampled)))
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MAXMID:
        mg = mg[np.argsort(-mc, kind="stable")[:MAXMID]]
    mg = np.sort(mg)
    return (np.array([len(stop)], dtype="<u8").tobytes() + stop.astype("<u8").tobytes()
            + mg.astype("<u8").tobytes())


MIDT = 0.20
MAXMID = 32000


def split_shared(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    if len(arr) == 0:
        return arr, arr
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def mid_bytes(mid):
    return (len(mid) + 7) // 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = split_shared(shared)
    mb = mid_bytes(mid)
    size = (BUDGET_BYTES - 1 - mb - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = np.unique(codes_of(text))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits = np.zeros(mb * 8, dtype=bool)
    if len(mid):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        midbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    k = int(max(1, min(len(ALLC), round(size / n * 0.693))))
    bits = np.zeros(size, dtype=bool)
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, m = split_shared(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: i for i, c in enumerate(m.tolist())}, mid_bytes(m))
    stop, midd, mb = _STOP_SETS[shared]
    size = (BUDGET_BYTES - 1 - mb - math.ceil(len(shared) / PARTITIONS)) * 8
    k = summary[0]
    consts = ALLC[:k]
    off = 1 + mb
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = midd.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END