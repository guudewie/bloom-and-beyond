# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.99
M_FREQ = 16000
FREQ_FRAC = 0.15
M5 = 8000
F5_LO = 0.15
F5_HI = 0.6
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xA0761D6478BD642F)


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    s4, s5 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_n(text, 4)))
            s5.append(np.unique(codes_n(text, 5)))
    ns = len(s4)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    is_stop = counts >= math.ceil(THRESHOLD * ns)
    stop = grams[is_stop]
    rest, rc = grams[~is_stop], counts[~is_stop]
    keep = rc >= FREQ_FRAC * ns
    rest, rc = rest[keep], rc[keep]
    order = np.argsort(-rc, kind="stable")[:M_FREQ]
    freq = np.sort(rest[order])
    del s4
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    k5 = (c5 >= F5_LO * ns) & (c5 <= F5_HI * ns)
    g5, c5 = g5[k5], c5[k5]
    # prefer closest to 50% -> most informative
    order = np.argsort(np.abs(c5 / ns - 0.4), kind="stable")[:M5]
    f5 = np.sort(g5[order])
    head = np.array([len(stop), len(freq), len(f5)], dtype="<u4").tobytes()
    return (head + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes()
            + f5.astype("<u8").tobytes())


def parse(shared: bytes):
    z = np.zeros(0, dtype=np.uint64)
    if len(shared) < 12:
        return z, z, z
    ns, nf, n5 = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
    o += 4 * ns
    freq = np.frombuffer(shared[o:o + 4 * nf], dtype="<u4").astype(np.uint64)
    o += 4 * nf
    f5 = np.frombuffer(shared[o:o + 8 * n5], dtype="<u8").astype(np.uint64)
    return stop, freq, f5


def _mark(table, codes, nbytes):
    bits = np.zeros(nbytes * 8, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(table) and len(codes):
        at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
        hit = table[at] == codes
        bits[at[hit]] = True
    return bits, hit


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq, f5 = parse(shared)
    fb = (len(freq) + 7) // 8
    f5b = (len(f5) + 7) // 8
    size = (BUDGET_BYTES - 1 - math.ceil(len(shared) / PARTITIONS) - fb - f5b) * 8
    codes = np.unique(codes_n(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits, hit = _mark(freq, codes, fb)
    codes = codes[~hit]
    c5 = np.unique(codes_n(text, 5))
    b5, _ = _mark(f5, c5, f5b)
    n = max(len(codes), 1)
    k = int(max(1, min(len(CONSTANTS), round(0.693 * size / n))))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(b5, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, f, f5 = parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(f.tolist())},
                          (len(f) + 7) // 8,
                          {c: i for i, c in enumerate(f5.tolist())},
                          (len(f5) + 7) // 8)
    stop, fidx, fb, f5idx, f5b = _CACHE[shared]
    size = (BUDGET_BYTES - 1 - math.ceil(len(shared) / PARTITIONS) - fb - f5b) * 8
    k = summary[0]
    consts = CONSTANTS[:k]
    b5 = 1 + fb
    base = 1 + fb + f5b
    for i in range(len(query) - 4):
        j = f5idx.get(int.from_bytes(query[i:i + 5], "little"))
        if j is not None and not (summary[b5 + (j >> 3)] >> (j & 7)) & 1:
            return False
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
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END