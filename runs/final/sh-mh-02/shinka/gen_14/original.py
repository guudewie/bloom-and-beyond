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


MID_LO = 0.2
MID_CAP = 16000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = grams[counts >= math.ceil(THRESHOLD * n)]
    sel = (counts < math.ceil(THRESHOLD * n)) & (counts >= math.ceil(MID_LO * n))
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MID_CAP:
        mg = mg[np.argsort(-mc, kind="stable")[:MID_CAP]]
    mid = np.sort(mg)
    return (len(stop).to_bytes(4, "little") + stop.astype("<u4").tobytes()
            + mid.astype("<u4").tobytes())


def _parse(shared: bytes):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int.from_bytes(shared[:4], "little")
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=4).astype(np.uint64)
    mid = np.frombuffer(shared, dtype="<u4", offset=4 + 4 * ns).astype(np.uint64)
    return stop, mid


def _sizes(shared: bytes, nmid: int):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mbytes = (nmid + 7) // 8
    return mbytes, (total - mbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = _parse(shared)
    mbytes, size = _sizes(shared, len(mid))
    codes = np.unique(codes_of(text))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    head = np.packbits(mbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, m = _parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: j for j, c in enumerate(m.tolist())},
                              _sizes(shared, len(m)))
    stop, mid, (mbytes, size) = _STOP_SETS[shared]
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
            p = mbytes + (position >> 3)
            if not (summary[p] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END