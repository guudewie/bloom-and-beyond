# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
STEP6 = 20
CHUNK = 20
THRESHOLD = 0.99
DICT_LOW = 0.2
DICT_MAX = 18000
D6_LOW = 0.1
D6_HIGH = 0.9
D6_MAX = 8000
CONSTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
          0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB,
          0x8EBC6AF09C88C6E3, 0x589965CC75374CC3)
M64 = (1 << 64) - 1


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    nsamp = 0
    sampled = []
    n6 = 0
    chunk = []
    acc_g, acc_c = [], []

    def flush():
        if not chunk:
            return
        g, c = np.unique(np.concatenate(chunk), return_counts=True)
        keep = c >= 2
        acc_g.append(g[keep])
        acc_c.append(c[keep].astype(np.int64))
        chunk.clear()

    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text, 4)).astype(np.uint32))
            nsamp += 1
        if i % STEP6 == 0:
            chunk.append(np.unique(codes_of(text, 6)))
            n6 += 1
            if len(chunk) >= CHUNK:
                flush()
    flush()
    if nsamp == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    stop_mask = counts >= math.ceil(THRESHOLD * nsamp)
    stop = np.sort(grams[stop_mask]).astype("<u4")
    dmask = (~stop_mask) & (counts >= math.ceil(DICT_LOW * nsamp))
    dg, dc = grams[dmask], counts[dmask]
    if len(dg) > DICT_MAX:
        dg = dg[np.argsort(-dc, kind="stable")[:DICT_MAX]]
    dg = np.sort(dg).astype("<u4")
    d6 = np.zeros(0, dtype="<u8")
    if acc_g:
        g = np.concatenate(acc_g)
        c = np.concatenate(acc_c)
        ug, inv = np.unique(g, return_inverse=True)
        uc = np.bincount(inv, weights=c)
        m = (uc >= D6_LOW * n6) & (uc <= D6_HIGH * n6)
        ug, uc = ug[m], uc[m]
        if len(ug) > D6_MAX:
            ug = ug[np.argsort(np.abs(uc / n6 - 0.5), kind="stable")[:D6_MAX]]
        d6 = np.sort(ug).astype("<u8")
    return (np.array([len(stop), len(dg), len(d6)], dtype="<u4").tobytes()
            + stop.tobytes() + dg.tobytes() + d6.tobytes())


def _parse(shared):
    if len(shared) < 12:
        z = np.zeros(0, np.uint64)
        return z, z, z
    ns, nd, n6 = np.frombuffer(shared[:12], dtype="<u4").tolist()
    off = 12
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=off).astype(np.uint64)
    off += 4 * ns
    dg = np.frombuffer(shared, dtype="<u4", count=nd, offset=off).astype(np.uint64)
    off += 4 * nd
    d6 = np.frombuffer(shared, dtype="<u8", count=n6, offset=off).astype(np.uint64)
    return stop, dg, d6


def _sizes(shared, nd, n6):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (nd + 7) // 8
    d6bytes = (n6 + 7) // 8
    return dbytes, d6bytes, max(8, (total - 1 - dbytes - d6bytes) * 8)


def _dictbits(d, codes, nbytes):
    bits = np.zeros(nbytes * 8, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(d) and len(codes):
        at = np.minimum(np.searchsorted(d, codes), len(d) - 1)
        hit = d[at] == codes
        bits[at[hit]] = True
    return bits, hit


def _best_k(m, n):
    if n <= 0:
        return 1
    best, bk = 2.0, 1
    for k in range(1, 9):
        f = (1 - math.exp(-k * n / m)) ** k
        if f < best:
            best, bk = f, k
    return bk


def build(text: bytes, shared: bytes) -> bytes:
    stop, dg, d6 = _parse(shared)
    dbytes, d6bytes, size = _sizes(shared, len(dg), len(d6))
    codes = np.unique(codes_of(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits, hit = _dictbits(dg, codes, dbytes)
    codes = codes[~hit]
    c6 = np.unique(codes_of(text, 6))
    b6, _ = _dictbits(d6, c6, d6bytes)
    k = _best_k(size, len(codes))
    bits = np.zeros(size, dtype=bool)
    for cc in CONSTS[:k]:
        if len(codes):
            pos = ((codes * np.uint64(cc)) >> np.uint64(32)) % np.uint64(size)
            bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dg, d6 = _parse(shared)
        dbytes, d6bytes, size = _sizes(shared, len(dg), len(d6))
        c = (frozenset(stop.tolist()),
             {v: i for i, v in enumerate(dg.tolist())},
             {v: i for i, v in enumerate(d6.tolist())},
             dbytes, d6bytes, size)
        _CACHE[shared] = c
    stop, dmap, d6map, dbytes, d6bytes, size = c
    if d6map:
        b6 = 1 + dbytes
        for i in range(len(query) - 5):
            j = d6map.get(int.from_bytes(query[i:i + 6], "little"))
            if j is not None and not (summary[b6 + (j >> 3)] >> (j & 7)) & 1:
                return False
    cs = CONSTS[:summary[0]]
    off = 1 + dbytes + d6bytes
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dmap.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for cc in cs:
            p = (((code * cc) & M64) >> 32) % size
            if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END