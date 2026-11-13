# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
LOW = 0.2
MAXD = 20000
CONSTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
          0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB,
          0x8EBC6AF09C88C6E3, 0x589965CC75374CC3)
SELC = 0xB492B66FBE98F273
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


D6_MAX = 6000


def train(partitions) -> bytes:
    sampled = []
    chunk, acc_g, acc_c = [], [], []
    n6 = 0

    def flush():
        if not chunk:
            return
        g, c = np.unique(np.concatenate(chunk), return_counts=True)
        k = c >= 2
        acc_g.append(g[k])
        acc_c.append(c[k].astype(np.int64))
        chunk.clear()

    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text).astype(np.uint32)))
        if i % 20 == 0:
            chunk.append(np.unique(codes_n(text, 6)))
            n6 += 1
            if len(chunk) >= 20:
                flush()
    flush()
    d6 = np.zeros(0, dtype="<u8")
    if acc_g:
        g = np.concatenate(acc_g)
        c = np.concatenate(acc_c)
        acc_g.clear()
        acc_c.clear()
        ug, inv = np.unique(g, return_inverse=True)
        uc = np.bincount(inv, weights=c) / n6
        m = (uc >= 0.1) & (uc <= 0.9)
        ug, uc = ug[m], uc[m]
        if len(ug) > D6_MAX:
            ug = ug[np.argsort(np.abs(uc - 0.5), kind="stable")[:D6_MAX]]
        d6 = np.sort(ug).astype("<u8")
    n = len(sampled)
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi]).astype("<u4")
    mid = (counts >= math.ceil(LOW * n)) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    order = np.argsort(-mc, kind="stable")[:MAXD]
    d = np.sort(mg[order]).astype("<u4")
    head = np.array([len(stop), len(d), len(d6)], dtype="<u4").tobytes()
    return head + stop.tobytes() + d.tobytes() + d6.tobytes()


def _parse(shared):
    if len(shared) < 12:
        z = np.zeros(0, np.uint64)
        return z, z, z
    ns, nd, n6 = np.frombuffer(shared[:12], dtype="<u4").tolist()
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=12).astype(np.uint64)
    d = np.frombuffer(shared, dtype="<u4", count=nd, offset=12 + 4 * ns).astype(np.uint64)
    d6 = np.frombuffer(shared, dtype="<u8", count=n6,
                       offset=12 + 4 * ns + 4 * nd).astype(np.uint64)
    return stop, d, d6


def _sizes(shared, nd, n6):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (nd + 7) // 8
    d6bytes = (n6 + 7) // 8
    return dbytes, d6bytes, (total - dbytes - d6bytes - 2) * 8


def _best_kt(m, n):
    if n <= 0:
        return 1, 256
    best, bk, bt = 3.0, 1, 256
    for t in range(256, 7, -8):
        f = t / 256.0
        nn = n * f
        for k in range(1, 9):
            fp = (1 - math.exp(-k * nn / m)) ** k
            e = (1 - f) + f * fp
            if e < best - 1e-9:
                best, bk, bt = e, k, t
    return bk, bt


def build(text: bytes, shared: bytes) -> bytes:
    stop, d, d6 = _parse(shared)
    dbytes, d6bytes, size = _sizes(shared, len(d), len(d6))
    b6 = np.zeros(d6bytes * 8, dtype=bool)
    c6 = np.unique(codes_n(text, 6))
    if len(d6) and len(c6):
        at = np.minimum(np.searchsorted(d6, c6), len(d6) - 1)
        h = d6[at] == c6
        b6[at[h]] = True
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(d) and len(codes):
        at = np.minimum(np.searchsorted(d, codes), len(d) - 1)
        hit = d[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    k, t = _best_kt(size, len(codes))
    if t < 256:
        sel = (codes * np.uint64(SELC)) >> np.uint64(56)
        codes = codes[sel < np.uint64(t)]
    bits = np.zeros(size, dtype=bool)
    for c in CONSTS[:k]:
        positions = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k, t - 1]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d, d6 = _parse(shared)
        dbytes, d6bytes, size = _sizes(shared, len(d), len(d6))
        c = (frozenset(s.tolist()), {v: i for i, v in enumerate(d.tolist())},
             {v: i for i, v in enumerate(d6.tolist())}, dbytes, d6bytes, size)
        _CACHE[shared] = c
    stop, dix, d6ix, dbytes, d6bytes, size = c
    k = summary[0]
    t = summary[1] + 1
    cs = CONSTS[:k]
    if d6ix:
        b = 2 + dbytes
        for i in range(len(query) - 5):
            j = d6ix.get(int.from_bytes(query[i:i + 6], "little"))
            if j is not None and not (summary[b + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = 2 + dbytes + d6bytes
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dix.get(code)
        if j is not None:
            if not (summary[2 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        if t < 256 and (((code * SELC) & M64) >> 56) >= t:
            continue
        for cc in cs:
            p = (((code * cc) & M64) >> 32) % size
            if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END