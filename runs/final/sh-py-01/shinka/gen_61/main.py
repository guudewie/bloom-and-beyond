# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
STEP6 = 20
THRESHOLD = 0.99
LOW = 0.30
MAX6 = 8000
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


def codes_of(data: bytes, n: int = 4) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _sel6(c):
    return ((c * np.uint64(0xD6E8FEB86659FD93)) >> np.uint64(61)) == 0


def _split(shared):
    if not shared:
        z = np.zeros(0, np.uint64)
        return z, z, z
    ns = int.from_bytes(shared[:8], "little")
    nf = int.from_bytes(shared[8:16], "little")
    n6 = int.from_bytes(shared[16:24], "little")
    a = np.frombuffer(shared, dtype="<u4", offset=24, count=ns + nf).astype(np.uint64)
    off = 24 + 4 * (ns + nf)
    raw = np.frombuffer(shared, dtype=np.uint8, offset=off, count=6 * n6).reshape(n6, 6)
    six = np.zeros(n6, np.uint64)
    for j in range(6):
        six |= raw[:, j].astype(np.uint64) << np.uint64(8 * j)
    return a[:ns], a[ns:], six


def train(partitions) -> bytes:
    s4 = []
    s6 = []
    n6p = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(text, 4)).astype(np.uint32))
        if i % STEP6 == 0:
            c = np.unique(codes_of(text, 6))
            s6.append(c[_sel6(c)])
            n6p += 1
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    m = len(s4)
    stop = grams[counts >= math.ceil(THRESHOLD * m)]
    freq = grams[(counts >= math.ceil(LOW * m)) & (counts < math.ceil(THRESHOLD * m))]
    del s4, grams, counts
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    p = c6 / max(n6p, 1)
    ok = (p >= 0.2) & (p <= 0.9)
    g6, p = g6[ok], p[ok]
    order = np.argsort(np.abs(p - 0.5), kind="stable")[:MAX6]
    six = np.sort(g6[order])
    raw = np.zeros((len(six), 6), np.uint8)
    for j in range(6):
        raw[:, j] = ((six >> np.uint64(8 * j)) & np.uint64(255)).astype(np.uint8)
    return (len(stop).to_bytes(8, "little") + len(freq).to_bytes(8, "little")
            + len(six).to_bytes(8, "little")
            + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes() + raw.tobytes())


def _mark(table, codes, nb):
    bits = np.zeros(nb, dtype=bool)
    if len(table) and len(codes):
        at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
        hit = table[at] == codes
        bits[at[hit]] = True
        return bits, codes[~hit]
    return bits, codes


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stop, freq, six = _split(shared)
    codes = np.unique(codes_of(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nb = (len(freq) + 7) // 8 * 8
    fbits, codes = _mark(freq, codes, nb)
    nb6 = (len(six) + 7) // 8 * 8
    c6 = np.unique(codes_of(text, 6))
    b6, _ = _mark(six, c6, nb6)
    size = total - nb - nb6 - 8
    n = max(len(codes), 1)
    k = max(1, min(3, int(size / n * math.log(2))))
    bits = np.zeros(size, dtype=bool)
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, f, x = _split(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: j for j, c in enumerate(f.tolist())},
                          (len(f) + 7) // 8,
                          {c: j for j, c in enumerate(x.tolist())},
                          (len(x) + 7) // 8)
    stop, fidx, nbytes, sidx, nb6 = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - nbytes * 8 - nb6 * 8 - 8
    consts = ALLC[:summary[0]]
    summary = summary[1:]
    for i in range(len(query) - 5):
        j = sidx.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[nbytes + (j >> 3)] >> (j & 7)) & 1:
            return False
    base = nbytes + nb6
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END