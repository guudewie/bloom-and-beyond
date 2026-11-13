# EVOLVE-BLOCK-START
import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
THRESHOLD = 0.99
LOW = 0.25
DMAX = 24000
D3 = 3000
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


def codes_n(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    s4 = []; s3 = []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        s4.append(np.unique(codes_n(text, 4)))
        s3.append(np.unique(codes_n(text, 3)))
    ns = len(s4)
    hi = math.ceil(THRESHOLD * ns); lo = math.ceil(LOW * ns)
    g, c = np.unique(np.concatenate(s4), return_counts=True)
    stop = np.sort(g[c >= hi])
    mid = (c < hi) & (c >= lo)
    mg, mc = g[mid], c[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    dic = np.sort(mg)
    g3, c3 = np.unique(np.concatenate(s3), return_counts=True)
    m3 = (c3 < hi) & (c3 >= lo)
    fg, fc = g3[m3], c3[m3]
    order = np.argsort(np.abs(fc - 0.5 * ns), kind="stable")[:D3]
    d3 = np.sort(fg[order])
    return (np.array([len(stop), len(dic), len(d3)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()
            + d3.astype("<u4").tobytes())


def _parse(shared):
    e = np.zeros(0, dtype=np.uint64)
    if not shared:
        return e, e, e
    a, b, c = np.frombuffer(shared[:12], dtype="<u4").tolist()
    arr = np.frombuffer(shared[12:], dtype="<u4").astype(np.uint64)
    return arr[:a], arr[a:a + b], arr[a + b:a + b + c]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), None
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic, d3 = _parse(shared)
    tbytes = (len(d3) + 7) // 8
    dbytes = (len(dic) + 7) // 8
    size = (total - 1 - tbytes - dbytes) * 8
    c3 = np.unique(codes_n(text, 3))
    tbits = np.zeros(tbytes * 8, dtype=bool)
    m3, at3 = _member(d3, c3)
    if at3 is not None:
        tbits[at3[m3].astype(np.int64)] = True
    codes = np.unique(codes_n(text, 4))
    m, _ = _member(stop, codes)
    codes = codes[~m]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    m, at = _member(dic, codes)
    if at is not None:
        dbits[at[m].astype(np.int64)] = True
    codes = codes[~m]
    n = max(len(codes), 1)
    k = int(min(3, max(1, round(size / n * 0.693))))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        pos = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(tbits, bitorder="little").tobytes()
            + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d, t = _parse(shared)
        tbytes = (len(t) + 7) // 8
        dbytes = (len(d) + 7) // 8
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {g: i for i, g in enumerate(d.tolist())},
                          {g: i for i, g in enumerate(t.tolist())},
                          tbytes, dbytes, (total - 1 - tbytes - dbytes) * 8)
    stop, dic, d3, tbytes, dbytes, size = _CACHE[shared]
    k = summary[0]
    if d3:
        for i in range(len(query) - 2):
            j = d3.get(int.from_bytes(query[i:i + 3], "little"))
            if j is not None and not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
    doff = 1 + tbytes
    boff = doff + dbytes
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[doff + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS[:k]:
            p = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END