# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.97
MIDT = 0.20
MAXMID = 15000
T6LO = 0.15
T6HI = 0.90
MAX6 = 12000
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
        0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)
SAMP = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def sample6(codes):
    return ((codes * np.uint64(SAMP)) >> np.uint64(62)) == np.uint64(0)


def train(partitions) -> bytes:
    s4, s6 = [], []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        s4.append(np.unique(codes_of(text, 4)))
        c6 = np.unique(codes_of(text, 6))
        s6.append(c6[sample6(c6)])
    m = len(s4)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    del s4
    hi = math.ceil(THRESHOLD * m)
    stop = grams[counts >= hi]
    sel = (counts < hi) & (counts >= math.ceil(MIDT * m))
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MAXMID:
        mg = mg[np.argsort(-mc, kind="stable")[:MAXMID]]
    mg = np.sort(mg)
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    sel = (c6 >= math.ceil(T6LO * m)) & (c6 < math.ceil(T6HI * m))
    g6, c6 = g6[sel], c6[sel]
    if len(g6) > MAX6:
        g6 = g6[np.argsort(-c6, kind="stable")[:MAX6]]
    g6 = np.sort(g6)
    head = np.array([len(stop), len(mg), len(g6)], dtype="<u8")
    return (head.tobytes() + stop.astype("<u8").tobytes() + mg.astype("<u8").tobytes()
            + g6.astype("<u8").tobytes())


def split_shared(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    if len(arr) < 3:
        e = np.zeros(0, dtype=np.uint64)
        return e, e, e
    a, b, c = int(arr[0]), int(arr[1]), int(arr[2])
    return arr[3:3 + a], arr[3 + a:3 + a + b], arr[3 + a + b:3 + a + b + c]


def nb(x):
    return (len(x) + 7) // 8


def bloom_size(shared, mb, m6):
    return (BUDGET_BYTES - 1 - mb - m6 - math.ceil(len(shared) / PARTITIONS)) * 8


def dict_bits(dic, codes):
    bits = np.zeros(nb(dic) * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        bits[at[hit]] = True
        return bits, hit
    return bits, np.zeros(len(codes), dtype=bool)


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, d6 = split_shared(shared)
    mb, m6 = nb(mid), nb(d6)
    size = bloom_size(shared, mb, m6)
    codes = np.unique(codes_of(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits, hit = dict_bits(mid, codes)
    codes = codes[~hit]
    c6 = np.unique(codes_of(text, 6))
    bits6, _ = dict_bits(d6, c6)
    n = max(len(codes), 1)
    k = int(max(1, min(len(ALLC), round(size / n * 0.693))))
    bits = np.zeros(size, dtype=bool)
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bits6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, m, d = split_shared(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(m.tolist())},
                          {c: i for i, c in enumerate(d.tolist())},
                          nb(m), nb(d))
    stop, midd, d6, mb, m6 = _CACHE[shared]
    size = bloom_size(shared, mb, m6)
    off6 = 1 + mb
    off = 1 + mb + m6
    for i in range(len(query) - 5):
        j = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[off6 + (j >> 3)] >> (j & 7)) & 1:
            return False
    k = summary[0]
    consts = ALLC[:k]
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = midd.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END