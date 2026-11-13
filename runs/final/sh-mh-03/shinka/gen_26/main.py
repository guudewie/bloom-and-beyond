# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.95
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


BAND_LOW = 0.0
BAND_MAX = 32000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = np.sort(grams[counts >= math.ceil(THRESHOLD * n)])
    bmask = (counts >= math.ceil(BAND_LOW * n)) & (counts < math.ceil(THRESHOLD * n))
    bg, bc = grams[bmask], counts[bmask]
    if len(bg) > BAND_MAX:
        bg = bg[np.argsort(-bc, kind="stable")[:BAND_MAX]]
    band = np.sort(bg)
    head = np.array([len(stop), len(band)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + band.astype("<u4").tobytes()


def _parse(shared):
    ns, nb = np.frombuffer(shared[:8], dtype="<u4")
    ns, nb = int(ns), int(nb)
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    band = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nb], dtype="<u4").astype(np.uint64)
    return stop, band


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS))
    stop, band = _parse(shared)
    bandbytes = (len(band) + 7) // 8
    size = (total - bandbytes) * 8
    codes = np.unique(codes_of(text))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    inb, at = _member(band, codes)
    bb = np.zeros(bandbytes * 8, dtype=bool)
    bb[at[inb]] = True
    codes = codes[~inb]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(bb, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, band = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(band.tolist())},
                          (len(band) + 7) // 8)
    stop, bandidx, bandbytes = _CACHE[shared]
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS))
    size = (total - bandbytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = bandidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            p = bandbytes + (position >> 3)
            if not (summary[p] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END