# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.9995
CONST = 0x9E3779B97F4A7C15
DICT_LOW = 0.22
DICT_MAX = 24000
T_MAX = 6000
T_LO = 0.2
T_HI = 0.8


def codes_of(data, n=N):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint32)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint32) << np.uint32(8 * j)
    return codes


def _merge(acc_g, acc_c, batch):
    g, c = np.unique(np.concatenate(batch), return_counts=True)
    allg = np.concatenate([acc_g, g])
    allc = np.concatenate([acc_c, c.astype(np.int64)])
    acc_g, inv = np.unique(allg, return_inverse=True)
    acc_c = np.bincount(inv, weights=allc).astype(np.int64)
    return acc_g, acc_c


def train(partitions) -> bytes:
    acc_g = np.zeros(0, np.uint32)
    acc_c = np.zeros(0, np.int64)
    tri = np.zeros(1 << 24, np.int32)
    batch = []
    nsamp = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            batch.append(np.unique(codes_of(text)))
            t = np.unique(codes_of(text, 3))
            tri[t] += 1
            nsamp += 1
            if len(batch) >= 200:
                acc_g, acc_c = _merge(acc_g, acc_c, batch)
                batch = []
    if batch:
        acc_g, acc_c = _merge(acc_g, acc_c, batch)
    if nsamp == 0:
        return b""
    grams, counts = acc_g, acc_c
    hi = math.ceil(THRESHOLD * nsamp)
    stop = np.sort(grams[counts >= hi])
    mask = (counts < hi) & (counts >= math.ceil(DICT_LOW * nsamp))
    dg, dc = grams[mask], counts[mask]
    order = np.argsort(-dc, kind="stable")[:DICT_MAX]
    dic = np.sort(dg[order])
    frac = tri / float(nsamp)
    cand = np.nonzero((frac >= T_LO) & (frac <= T_HI))[0]
    sc = np.abs(frac[cand] - 0.5)
    tsel = np.sort(cand[np.argsort(sc, kind="stable")[:T_MAX]]).astype(np.uint32)
    head = np.array([len(stop), len(dic), len(tsel)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes()
            + dic.astype("<u4").tobytes() + tsel.astype("<u4").tobytes())


def _parse(shared):
    z = np.zeros(0, np.uint32)
    if len(shared) < 12:
        return z, z, z
    ns, nd, nt = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4"); o += 4 * ns
    dic = np.frombuffer(shared[o:o + 4 * nd], dtype="<u4"); o += 4 * nd
    tri = np.frombuffer(shared[o:o + 4 * nt], dtype="<u4")
    return stop, dic, tri


def _sizes(shared, nd, nt):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mb = (nd + 7) // 8
    tb = (nt + 7) // 8
    return mb, tb, (total - mb - tb) * 8


def _member(arr, codes):
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, dic, tri = _parse(shared)
    mb, tb, size = _sizes(shared, len(dic), len(tri))
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        m, _ = _member(stop, codes)
        codes = codes[~m]
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(dic) and len(codes):
        m, at = _member(dic, codes)
        dbits[at[m]] = True
        codes = codes[~m]
    tbits = np.zeros(tb * 8, dtype=bool)
    t = np.unique(codes_of(text, 3))
    if len(tri) and len(t):
        m, at = _member(tri, t)
        tbits[at[m]] = True
    codes = codes.astype(np.uint64)
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(tbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, tri = _parse(shared)
        mb, tb, size = _sizes(shared, len(dic), len(tri))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())},
             {g: i for i, g in enumerate(tri.tolist())}, mb, tb, size)
        _CACHE[shared] = c
    stop, dic, tri, mb, tb, size = c
    for i in range(len(query) - 2):
        idx = tri.get(int.from_bytes(query[i:i + 3], "little"))
        if idx is not None and not (summary[mb + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    off = mb + tb
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END