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
    is_stop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = grams[is_stop]
    rest, rc = grams[~is_stop], counts[~is_stop]
    order = np.argsort(-rc, kind="stable")[:M_FREQ]
    freq = np.sort(rest[order])
    head = np.array([len(stop), len(freq)], dtype="<u4").tobytes()
    return head + stop.astype("<u8").tobytes() + freq.astype("<u8").tobytes()


M_FREQ = 4096


def parse(shared: bytes):
    if len(shared) < 8:
        return np.zeros(0, dtype="<u8"), np.zeros(0, dtype="<u8")
    ns, nf = np.frombuffer(shared[:8], dtype="<u4")
    ns, nf = int(ns), int(nf)
    stop = np.frombuffer(shared[8:8 + 8 * ns], dtype="<u8")
    freq = np.frombuffer(shared[8 + 8 * ns:8 + 8 * (ns + nf)], dtype="<u8")
    return stop, freq


def bitmap_bytes(freq) -> int:
    return (len(freq) + 7) // 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = parse(shared)
    fb = bitmap_bytes(freq)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb) * 8
    codes = np.unique(codes_of(text))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(fb * 8, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    fpart = np.packbits(fbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return fpart + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, f = parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: i for i, c in enumerate(f.tolist())},
                              bitmap_bytes(f))
    stop, fidx, fb = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb) * 8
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
            if not (summary[fb + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END