# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


LOW = 0.25


def _split(shared):
    if not shared:
        return np.zeros(0, "<u8"), np.zeros(0, "<u8")
    ns = int.from_bytes(shared[:8], "little")
    arr = np.frombuffer(shared, dtype="<u8", offset=8)
    return arr[:ns], arr[ns:]


TAG = np.uint64(1 << 62)
LOW5 = 0.30
STEP5 = 40


def codes5_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - 4, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(5):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes | TAG


def train(partitions) -> bytes:
    sampled = []
    s5 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP5 == 0:
            s5.append(np.unique(codes5_of(text)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8")
    freq = grams[(counts >= math.ceil(LOW * len(sampled))) &
                 (counts < math.ceil(THRESHOLD * len(sampled)))].astype("<u8")
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    f5 = g5[(c5 >= math.ceil(LOW5 * len(sampled) * STEP / STEP5)) &
            (c5 < math.ceil(THRESHOLD * len(sampled) * STEP / STEP5))].astype("<u8")
    freq = np.sort(np.concatenate([freq, f5])).astype("<u8")
    return len(stop).to_bytes(8, "little") + stop.tobytes() + freq.tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = np.unique(codes_of(text))
    stop, freq = _split(shared)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nb = (len(freq) + 7) // 8 * 8
    fbits = np.zeros(nb, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    if len(freq):
        c5 = np.unique(codes5_of(text))
        if len(c5):
            at = np.minimum(np.searchsorted(freq, c5), len(freq) - 1)
            hit = freq[at] == c5
            fbits[at[hit]] = True
    size = total - nb
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, f = _split(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: j for j, c in enumerate(f.tolist())},
                              (len(f) + 7) // 8)
    stop, fidx, nbytes = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - nbytes * 8
    for i in range(len(query) - 4):
        code = int.from_bytes(query[i:i + 5], "little") | (1 << 62)
        j = fidx.get(code)
        if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
            return False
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