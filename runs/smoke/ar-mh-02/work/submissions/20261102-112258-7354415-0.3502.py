import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4  # short filter: 4-grams, minus the shared stop-list
LONG = 8  # long filter: 8-grams, no stop-list; used for queries of 8+ bytes
FRAC = 0.5  # share of the budget given to the short filter
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes, n: int = N) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8").tobytes()


def _split(shared: bytes):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    short = int(total * FRAC)
    return short, total - short


def _fill(codes: np.ndarray, size_bytes: int) -> bytes:
    size = size_bytes * 8
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    short, long_ = _split(shared)
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    return _fill(codes, short) + _fill(codes_of(text, LONG), long_)


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def _hits(filt: bytes, code: int, size: int) -> bool:
    for constant in CONSTANTS:
        position = (((code * constant) % (1 << 64)) >> 32) % size
        if not (filt[position >> 3] >> (position & 7)) & 1:
            return False
    return True


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    short, long_ = _split(shared)
    short_filter, long_filter = summary[:short], summary[short:]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        if not _hits(short_filter, code, short * 8):
            return False
    if len(query) >= LONG:
        for i in range(len(query) - LONG + 1):
            code = int.from_bytes(query[i:i + LONG], "little")
            if not _hits(long_filter, code, long_ * 8):
                return False
    return True
