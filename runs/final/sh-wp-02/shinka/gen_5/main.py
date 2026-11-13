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


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8").tobytes()


TRI_BYTES = 4096


def _make_map():
    m = np.full(256, 31, dtype=np.uint64)
    for c in range(26):
        m[ord('a') + c] = c
        m[ord('A') + c] = c
    m[ord(' ')] = 26
    for c in range(10):
        m[ord('0') + c] = 27
    m[ord('.')] = 28
    m[ord(',')] = 30
    m[ord('\n')] = 29
    m[ord('-')] = 29
    m[ord("'")] = 29
    m[128:] = 25 + 5  # 30? keep distinct below
    m[128:] = 31
    m[ord('(')] = 30
    m[ord(')')] = 30
    return m


FOLD = _make_map()
# give non-ascii its own symbol: reassign '.'/',' share 28? keep simple
FOLD[128:] = 31
FOLD_LIST = FOLD.tolist()


def tri_codes(data: bytes) -> np.ndarray:
    buf = FOLD[np.frombuffer(data, dtype=np.uint8)]
    w = max(len(buf) - 2, 0)
    return (buf[:w] << np.uint64(10)) | (buf[1:1 + w] << np.uint64(5)) | buf[2:2 + w]


def build(text: bytes, shared: bytes) -> bytes:
    tri = np.zeros(32768, dtype=bool)
    tc = tri_codes(text)
    if len(tc):
        tri[tc.astype(np.int64)] = True
    tri_part = np.packbits(tri, bitorder="little").tobytes()
    return tri_part + _bloom(text, shared)


def _bloom(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - TRI_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    f = [FOLD_LIST[b] for b in query]
    for i in range(len(f) - 2):
        p = (f[i] << 10) | (f[i + 1] << 5) | f[i + 2]
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    summary = summary[TRI_BYTES:]
    size = (BUDGET_BYTES - TRI_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END