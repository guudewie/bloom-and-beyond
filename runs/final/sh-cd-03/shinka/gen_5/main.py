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


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))]
    sel = (counts < math.ceil(THRESHOLD * len(sampled))) & (counts >= math.ceil(MID * len(sampled)))
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = mg[order]
    return (np.array([len(stop)], dtype="<u8").tobytes() + stop.astype("<u8").tobytes()
            + mid.astype("<u8").tobytes())


MID = 0.6
MID_CAP = 16000
_PARSED = {}


def parse(shared):
    if shared not in _PARSED:
        arr = np.frombuffer(shared, dtype="<u8") if shared else np.zeros(1, dtype="<u8")
        s = int(arr[0]) if len(arr) else 0
        stop = np.sort(arr[1:1 + s])
        mid = arr[1 + s:]
        order = np.argsort(mid, kind="stable")
        size = (BUDGET_BYTES - 1 - math.ceil(len(shared) / PARTITIONS) - (len(mid) + 7) // 8) * 8
        _PARSED[shared] = (stop, mid[order], order, frozenset(stop.tolist()),
                           {int(c): i for i, c in enumerate(mid.tolist())}, len(mid), size)
    return _PARSED[shared]


def build(text: bytes, shared: bytes) -> bytes:
    stop, msorted, morder, _, _, m, size = parse(shared)
    codes = np.unique(codes_of(text))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(max(m, 0) + ((-m) % 8), dtype=bool)
    if m:
        at = np.minimum(np.searchsorted(msorted, codes), m - 1)
        hit = msorted[at] == codes
        mbits[morder[at[hit]]] = True
        codes = codes[~hit]
    mbytes = np.packbits(mbits, bitorder="little").tobytes() if m else b""
    n = max(len(codes), 1)
    k = int(max(1, min(8, round(size / n * math.log(2)))))
    bits = np.zeros(size, dtype=bool)
    for constant in MULTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return bytes([k]) + mbytes + np.packbits(bits, bitorder="little").tobytes()


MULTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
         0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB,
         0x8EBC6AF09C88C6E3, 0x589965CC75374CC3)


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    _, _, _, stop, middict, m, size = parse(shared)
    off = 1 + (m + 7) // 8
    k = summary[0]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = middict.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in MULTS[:k]:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END