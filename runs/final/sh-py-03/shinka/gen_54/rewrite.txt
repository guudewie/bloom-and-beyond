# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
CONSTANT = 0x9E3779B97F4A7C15
M = 6
STEPM = 30
MAXM = 5000
MAXDICT = 20000
M32 = (1 << 32) - 1


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    sm = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEPM == 0:
            sm.append(np.unique(codes_of(text, M)))
    gm, cm = np.unique(np.concatenate(sm), return_counts=True)
    nm = len(sm)
    del sm
    keep = (cm >= math.ceil(0.12 * nm)) & (cm <= int(0.9 * nm))
    gm, cm = gm[keep], cm[keep]
    if len(gm) > MAXM:
        gm = gm[np.argsort(-cm, kind="stable")[:MAXM]]
    gm = np.sort(gm)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = grams[counts >= math.ceil(THRESHOLD * n)]
    mid = (counts < math.ceil(THRESHOLD * n)) & (counts >= math.ceil(0.2 * n))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > MAXDICT:
        mg = mg[np.argsort(-mc, kind="stable")[:MAXDICT]]
    mg = np.sort(mg)
    head = np.array([len(stop), len(mg), len(gm)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes() + gm.astype("<u8").tobytes()


def _parse(shared):
    if len(shared) < 12:
        z = np.zeros(0, np.uint64)
        return z, z, z
    ns, nd, nm = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    arr = np.frombuffer(shared[12:12 + 4 * (ns + nd)], dtype="<u4").astype(np.uint64)
    am = np.frombuffer(shared[12 + 4 * (ns + nd):12 + 4 * (ns + nd) + 8 * nm], dtype="<u8").astype(np.uint64)
    return arr[:ns], arr[ns:], am


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stop, dic, dm = _parse(shared)
    nd, nm = len(dic), len(dm)
    bits = np.zeros(total, dtype=bool)
    if nm:
        c = np.unique(codes_of(text, M))
        if len(c):
            at = np.minimum(np.searchsorted(dm, c), nm - 1)
            hit = dm[at] == c
            bits[total - nm + at[hit].astype(np.int64)] = True
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    if nd and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), nd - 1)
        hit = dic[at] == codes
        bits[at[hit].astype(np.int64)] = True
        codes = codes[~hit]
    size = total - nd - nm
    if len(codes):
        h = codes * np.uint64(CONSTANT)
        p1 = (h >> np.uint64(32)) % np.uint64(size)
        p2 = (h & np.uint64(M32)) % np.uint64(size)
        bits[nd + p1.astype(np.int64)] = True
        bits[nd + p2.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d, e = _parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(d.tolist())},
                          {c: i for i, c in enumerate(e.tolist())})
    stop, dic, dm = _CACHE[shared]
    nd, nm = len(dic), len(dm)
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    size = total - nd - nm
    base = total - nm
    if nm:
        for i in range(len(query) - M + 1):
            j = dm.get(int.from_bytes(query[i:i + M], "little"))
            if j is not None:
                p = base + j
                if not (summary[p >> 3] >> (p & 7)) & 1:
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
        h = (code * CONSTANT) % (1 << 64)
        p = nd + (h >> 32) % size
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
        p = nd + (h & M32) % size
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END