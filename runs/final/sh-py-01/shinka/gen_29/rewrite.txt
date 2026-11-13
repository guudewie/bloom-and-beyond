# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
LOW = 0.22
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _split(shared):
    if not shared:
        return np.zeros(0, "<u8"), np.zeros(0, "<u8")
    ns = int.from_bytes(shared[:8], "little")
    arr = np.frombuffer(shared, dtype="<u8", offset=8)
    return arr[:ns], arr[ns:]


def _layout(shared, nfreq):
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    nb = (nfreq + 7) // 8 * 8
    return nb, total - nb - 8


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = grams[counts >= hi].astype("<u8")
    freq = grams[(counts >= lo) & (counts < hi)].astype("<u8")
    return len(stop).to_bytes(8, "little") + stop.tobytes() + freq.tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    codes = np.unique(codes_of(text))
    stop, freq = _split(shared)
    nb, size = _layout(shared, len(freq))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(nb, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    k = max(1, min(len(CONSTANTS), int(round(size / n * math.log(2)))))
    bits = np.zeros(size, dtype=bool)
    for c in CONSTANTS[:k]:
        pos = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    st = _CACHE.get(shared)
    if st is None:
        s, f = _split(shared)
        nb, size = _layout(shared, len(f))
        st = (frozenset(s.tolist()), {c: j for j, c in enumerate(f.tolist())},
              nb // 8, size)
        _CACHE[shared] = st
    stop, fidx, nbytes, size = st
    k = summary[0]
    base = 1 + nbytes
    consts = CONSTANTS[:k]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for c in consts:
            p = (((code * c) % (1 << 64)) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END