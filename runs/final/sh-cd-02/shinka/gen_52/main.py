# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.99
M_FREQ = 20000
FREQ_FRAC = 0.15
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xA0761D6478BD642F)


def codes_of(data: bytes) -> np.ndarray:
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
    keep = rc >= FREQ_FRAC * len(sampled)
    rest, rc = rest[keep], rc[keep]
    order = np.argsort(-rc, kind="stable")[:M_FREQ]
    freq = np.sort(rest[order])
    head = np.array([len(stop), len(freq)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes()


def parse(shared: bytes):
    if len(shared) < 8:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64)
    ns, nf = np.frombuffer(shared[:8], dtype="<u4")
    ns, nf = int(ns), int(nf)
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    freq = np.frombuffer(shared[8 + 4 * ns:8 + 4 * (ns + nf)], dtype="<u4").astype(np.uint64)
    return stop, freq


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = parse(shared)
    fb = (len(freq) + 7) // 8
    size = (BUDGET_BYTES - 1 - math.ceil(len(shared) / PARTITIONS) - fb) * 8
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(fb * 8, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    fpart = np.packbits(fbits, bitorder="little").tobytes()
    if len(codes) * 4 <= size // 8:
        return bytes([0]) + fpart + np.sort(codes).astype("<u4").tobytes()
    n = max(len(codes), 1)
    k = int(max(1, min(len(CONSTANTS), round(0.693 * size / n))))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return bytes([k]) + fpart + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}
_EX = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, f = parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(f.tolist())},
                          (len(f) + 7) // 8)
    stop, fidx, fb = _CACHE[shared]
    size = (BUDGET_BYTES - 1 - math.ceil(len(shared) / PARTITIONS) - fb) * 8
    k = summary[0]
    consts = CONSTANTS[:k]
    base = 1 + fb
    exact = None
    if k == 0:
        exact = _EX.get(summary)
        if exact is None:
            if len(_EX) > 2000:
                _EX.clear()
            exact = frozenset(np.frombuffer(summary[base:], dtype="<u4").tolist())
            _EX[summary] = exact
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in seen or code in stop:
            continue
        seen.add(code)
        j = fidx.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        if exact is not None:
            if code not in exact:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END