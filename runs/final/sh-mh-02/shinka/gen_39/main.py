# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DMAX = 10000
LOW = 0.08
D6 = 7000
D8 = 7000
HI = 0.85
M64 = (1 << 64) - 1


def ncodes(data, n, hashed):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    if hashed:
        codes = (codes * np.uint64(CONSTANTS[0])) >> np.uint64(32)
    return np.unique(codes)


def _merge(g, c, parts):
    allg = np.concatenate([g] + parts)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in parts])
    ug, inv = np.unique(allg, return_inverse=True)
    uc = np.bincount(inv, weights=allc).astype(np.int64)
    return ug, uc


def _pick(g, c, n, dmax):
    if n == 0 or len(g) == 0:
        return np.zeros(0, dtype=np.uint64)
    ok = (c <= HI * n) & (c >= 3)
    g, c = g[ok], c[ok]
    if len(g) > dmax:
        g = g[np.argsort(-c, kind="stable")[:dmax]]
    return np.sort(g).astype(np.uint64)


def train(partitions) -> bytes:
    sampled = []
    st = {6: [np.zeros(0, np.uint64), np.zeros(0, np.int64), []],
          8: [np.zeros(0, np.uint64), np.zeros(0, np.int64), []]}
    nl = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % 20 == 0:
            nl += 1
            for n in (6, 8):
                s = st[n]
                s[2].append(ncodes(text, n, n == 6))
                if len(s[2]) >= 25:
                    g, c = _merge(s[0], s[1], s[2])
                    k = c >= 2
                    s[0], s[1], s[2] = g[k], c[k], []
    for n in (6, 8):
        s = st[n]
        if s[2]:
            s[0], s[1] = _merge(s[0], s[1], s[2])
    d6 = _pick(st[6][0], st[6][1], nl, D6)
    d8 = _pick(st[8][0], st[8][1], nl, D8)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = grams[counts >= hi]
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        order = np.argsort(-mc, kind="stable")[:DMAX]
        mg = mg[order]
    mg = np.sort(mg)
    head = np.array([len(stop), len(mg), len(d6), len(d8)], dtype="<u8")
    return np.concatenate([head, stop.astype("<u8"), mg.astype("<u8"),
                           d6.astype("<u8"), d8.astype("<u8")]).astype("<u8").tobytes()


def _parse(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    e = np.zeros(0, dtype=np.uint64)
    if len(arr) < 4:
        return e, e, e, e
    a, b, c, d = (int(x) for x in arr[:4])
    o = 4
    return (arr[o:o + a], arr[o + a:o + a + b], arr[o + a + b:o + a + b + c],
            arr[o + a + b + c:o + a + b + c + d])


def _bits(codes, table):
    bits = np.zeros(((len(table) + 7) // 8) * 8, dtype=bool)
    if len(table) and len(codes):
        at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
        bits[at[table[at] == codes]] = True
    return np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    codes = np.unique(codes_of(text))
    stop, dic, d6, d8 = _parse(shared)
    extra = _bits(ncodes(text, 6, True), d6) + _bits(ncodes(text, 8, False), d8)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbytes = (len(dic) + 7) // 8
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        ind = dic[at] == codes
        dbits[at[ind]] = True
        codes = codes[~ind]
    head = np.packbits(dbits, bitorder="little").tobytes() + extra
    dbytes += len(extra)
    size = (total - dbytes) * 8
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, d, d6, d8 = _parse(shared)
        b4 = (len(d) + 7) // 8
        b6 = (len(d6) + 7) // 8
        b8 = (len(d8) + 7) // 8
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {g: i for i, g in enumerate(d.tolist())}, b4 + b6 + b8,
                              {g: i for i, g in enumerate(d6.tolist())},
                              {g: i for i, g in enumerate(d8.tolist())}, b4, b4 + b6)
    stop, dic, dbytes, m6, m8, o6, o8 = _STOP_SETS[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - dbytes) * 8
    c0 = CONSTANTS[0]
    if m8:
        for i in range(len(query) - 7):
            j = m8.get(int.from_bytes(query[i:i + 8], "little"))
            if j is not None and not (summary[o8 + (j >> 3)] >> (j & 7)) & 1:
                return False
    if m6:
        for i in range(len(query) - 5):
            code = int.from_bytes(query[i:i + 6], "little")
            j = m6.get(((code * c0) & M64) >> 32)
            if j is not None and not (summary[o6 + (j >> 3)] >> (j & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END