# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


LOW = 0.2
DMAX = 32000


D5 = 4000


def _codes5(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 4, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(5):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def _merge(g, c, ng, nc):
    u, inv = np.unique(np.concatenate([g, ng]), return_inverse=True)
    s = np.zeros(len(u), dtype=np.int64)
    np.add.at(s, inv, np.concatenate([c, nc]))
    return u, s


def train(partitions) -> bytes:
    sampled = []
    g5 = np.zeros(0, np.uint64); c5 = np.zeros(0, np.int64); buf5 = []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        sampled.append(np.unique(codes_of(text)))
        buf5.append(np.unique(_codes5(text)))
        if len(buf5) >= 50:
            u, cc = np.unique(np.concatenate(buf5), return_counts=True)
            k = cc >= 3
            g5, c5 = _merge(g5, c5, u[k], cc[k].astype(np.int64))
            buf5 = []
    if buf5:
        u, cc = np.unique(np.concatenate(buf5), return_counts=True)
        k = cc >= 2
        g5, c5 = _merge(g5, c5, u[k], cc[k].astype(np.int64))
    ns = len(sampled)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= hi])
    mid = (counts < hi) & (counts >= math.ceil(LOW * len(sampled)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    dic = np.sort(mg)
    m5 = (c5 < hi) & (c5 >= math.ceil(0.25 * ns))
    fg, fc = g5[m5], c5[m5]
    d5 = np.sort(fg[np.argsort(np.abs(fc - 0.5 * ns), kind="stable")[:D5]])
    return (np.array([len(stop), len(dic), len(d5)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()
            + d5.astype("<u8").tobytes())


def _parse(shared):
    e = np.zeros(0, dtype=np.uint64)
    if not shared:
        return e, e, e
    a, b, c = np.frombuffer(shared[:12], dtype="<u4").tolist()
    o = 12
    s = np.frombuffer(shared[o:o + 4 * a], dtype="<u4").astype(np.uint64); o += 4 * a
    d = np.frombuffer(shared[o:o + 4 * b], dtype="<u4").astype(np.uint64); o += 4 * b
    f = np.frombuffer(shared[o:o + 8 * c], dtype="<u8").astype(np.uint64)
    return s, d, f


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), None
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _sizes(shared, ndic, nf=0):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (ndic + 7) // 8 + (nf + 7) // 8
    return dbytes, (total - 1 - dbytes) * 8


MULTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
         0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB,
         0x8EBC6AF09C88C6E3, 0x589965CC75374CC3)


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, d5 = _parse(shared)
    dbytes, size = _sizes(shared, len(dic), len(d5))
    ofs = ((len(dic) + 7) // 8) * 8
    codes = np.unique(codes_of(text))
    m, _ = _member(stop, codes)
    codes = codes[~m]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    m, at = _member(dic, codes)
    if at is not None:
        dbits[at[m].astype(np.int64)] = True
    codes = codes[~m]
    m5, at5 = _member(d5, np.unique(_codes5(text)))
    if at5 is not None:
        dbits[ofs + at5[m5].astype(np.int64)] = True
    n = max(len(codes), 1)
    k = int(max(1, min(8, round(size / n * math.log(2)))))
    bits = np.zeros(size, dtype=bool)
    for constant in MULTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, d, f = _parse(shared)
        dbytes, size = _sizes(shared, len(d), len(f))
        ofs = ((len(d) + 7) // 8) * 8
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {g: i for i, g in enumerate(d.tolist())},
                              {g: i + ofs for i, g in enumerate(f.tolist())},
                              dbytes, size)
    stop, dic, d5, dbytes, size = _STOP_SETS[shared]
    k = summary[0]
    base = 1 + dbytes
    if d5:
        for i in range(len(query) - 4):
            j = d5.get(int.from_bytes(query[i:i + 5], "little"))
            if j is not None and not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in MULTS[:k]:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END