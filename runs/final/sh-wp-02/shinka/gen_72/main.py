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


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))]
    mid = grams[(counts < math.ceil(THRESHOLD * len(sampled))) & (counts >= math.ceil(MID * len(sampled)))]
    return (np.array([len(stop)], dtype="<u4").tobytes() + stop.astype("<u4").tobytes()
            + mid.astype("<u4").tobytes())


MID = 0.45


def split_shared(shared):
    if not shared:
        return np.zeros(0, dtype="<u8"), np.zeros(0, dtype="<u8")
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS))
    stop, mid = split_shared(shared)
    mbytes = (len(mid) + 7) // 8
    size = (total - mbytes) * 8
    allc = codes_of(text)
    freqset = np.unique(np.concatenate([stop, mid]))
    pairs = np.zeros(0, dtype=np.uint64)
    if len(freqset) and len(allc) > 1:
        at = np.minimum(np.searchsorted(freqset, allc), len(freqset) - 1)
        fq = freqset[at] == allc
        ok = fq[:-1] & fq[1:]
        buf = np.frombuffer(text, dtype=np.uint8)
        idx = np.nonzero(ok)[0]
        pairs = np.unique(allc[idx] | (buf[idx + 4].astype(np.uint64) << np.uint64(32)))
    codes = np.unique(allc)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    prefix = np.packbits(mbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    if len(pairs):
        positions = ((pairs * np.uint64(PC)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return prefix + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process
PC = 0xD6E8FEB86659FD93


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, m = split_shared(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: i for i, c in enumerate(m.tolist())}, (len(m) + 7) // 8)
    stop, midmap, mbytes = _STOP_SETS[shared]
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS))
    size = (total - mbytes) * 8
    for i in range(len(query) - N):
        a = int.from_bytes(query[i:i + N], "little")
        b = int.from_bytes(query[i + 1:i + 1 + N], "little")
        if (a in stop or a in midmap) and (b in stop or b in midmap):
            code = a | (query[i + 4] << 32)
            position = (((code * PC) % (1 << 64)) >> 32) % size
            if not (summary[mbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = midmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[mbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END