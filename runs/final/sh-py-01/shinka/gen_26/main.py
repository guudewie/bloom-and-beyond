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


LOW5 = 0.2


def codes_of(data: bytes, n: int = N) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


LOW = 0.25


def _split(shared):
    if not shared:
        z = np.zeros(0, "<u8")
        return z, z, z
    ns = int.from_bytes(shared[:8], "little")
    nf = int.from_bytes(shared[8:16], "little")
    arr = np.frombuffer(shared, dtype="<u8", offset=16)
    return arr[:ns], arr[ns:ns + nf], arr[ns + nf:]


def train(partitions) -> bytes:
    sampled = []
    sampled5 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
            if i % (2 * STEP) == 0:
                sampled5.append(np.unique(codes_of(text, 5)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8")
    freq = grams[(counts >= math.ceil(LOW * len(sampled))) &
                 (counts < math.ceil(THRESHOLD * len(sampled)))].astype("<u8")
    del sampled
    g5, c5 = np.unique(np.concatenate(sampled5), return_counts=True)
    m = len(sampled5)
    freq5 = g5[(c5 >= math.ceil(LOW5 * m)) & (c5 < math.ceil(THRESHOLD * m))].astype("<u8")
    return (len(stop).to_bytes(8, "little") + len(freq).to_bytes(8, "little")
            + stop.tobytes() + freq.tobytes() + freq5.tobytes())


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = np.unique(codes_of(text))
    stop, freq, freq5 = _split(shared)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nb = (len(freq) + len(freq5) + 7) // 8 * 8
    fbits = np.zeros(nb, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    if len(freq5):
        c5 = np.unique(codes_of(text, 5))
        if len(c5):
            at = np.minimum(np.searchsorted(freq5, c5), len(freq5) - 1)
            hit = freq5[at] == c5
            fbits[len(freq) + at[hit]] = True
    size = total - nb
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, f, f5 = _split(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: j for j, c in enumerate(f.tolist())},
                              (len(f) + len(f5) + 7) // 8,
                              {c: j + len(f) for j, c in enumerate(f5.tolist())})
    stop, fidx, nbytes, f5idx = _STOP_SETS[shared]
    for i in range(len(query) - 4):
        j = f5idx.get(int.from_bytes(query[i:i + 5], "little"))
        if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
            return False
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - nbytes * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[nbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END