# EVOLVE-BLOCK-START
import math
import zlib
import bz2

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.95
VMAX = 150000
VMIN_FRAC = 0.003
TRACK_CAP_FRAC = 0.55
HC = 0x9E3779B97F4A7C15
HC2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    acc = []
    n = 0
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            acc.append(np.unique(codes_of(t)))
            n += 1
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(acc), return_counts=True)
    frac = counts / n
    stop = np.sort(grams[frac >= STOP_T])
    cand = (frac < STOP_T) & (frac >= VMIN_FRAC)
    cg = grams[cand]
    cf = frac[cand]
    order = np.argsort(-cf, kind="stable")[:VMAX]
    tg = cg[order]
    tb = np.floor(np.log2(cf[order]) * 4).astype(np.int64)
    o2 = np.lexsort((tg, -tb))
    tracked = tg[o2]
    hdr = np.array([len(stop), len(tracked)], dtype="<u4").tobytes()

    def dl(a):
        a = a.astype(np.uint32)
        if len(a) == 0:
            return b""
        d = np.diff(a, prepend=np.uint32(0)).astype("<u4")
        return d.tobytes()
    return zlib.compress(hdr + dl(stop) + dl(tracked), 9)


_CACHE = {}


def parse(shared):
    if shared in _CACHE:
        return _CACHE[shared]
    if len(shared) < 8:
        r = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, np.int64), frozenset(), {})
    else:
        raw = zlib.decompress(shared)
        ns, nt = np.frombuffer(raw[:8], dtype="<u4").tolist()

        def ud(b):
            d = np.frombuffer(b, dtype="<u4").astype(np.uint64)
            return (np.cumsum(d) & np.uint64(0xFFFFFFFF)).astype(np.uint64)
        stop = ud(raw[8:8 + 4 * ns])
        tr = ud(raw[8 + 4 * ns:8 + 4 * ns + 4 * nt])
        srt = np.argsort(tr, kind="stable")
        r = (stop, tr[srt], srt.astype(np.int64), frozenset(stop.tolist()),
             {c: i for i, c in enumerate(tr.tolist())})
    _CACHE[shared] = r
    return r


def total_bytes(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def build(text: bytes, shared: bytes) -> bytes:
    stop, trs, trank, _, _ = parse(shared)
    nt = len(trs)
    tot = total_bytes(shared)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    ranks = np.zeros(0, dtype=np.int64)
    rest = codes
    if nt and len(codes):
        at = np.minimum(np.searchsorted(trs, codes), nt - 1)
        hit = trs[at] == codes
        ranks = trank[at[hit]]
        rest = codes[~hit]
        rcodes = codes[hit]
    else:
        rcodes = np.zeros(0, dtype=np.uint64)
    full = np.zeros(max(nt, 1), dtype=bool)
    if len(ranks):
        full[ranks] = True
    cap = int(tot * TRACK_CAP_FRAC)

    def comp(k):
        if k == 0:
            return (0, b"")
        raw = np.packbits(full[:k], bitorder="little").tobytes()
        a = zlib.compress(raw, 9)
        b = bz2.compress(raw, 9)
        if len(b) < len(a):
            return (1, b)
        return (0, a)

    k = nt
    flag, blob = comp(k)
    if len(blob) > cap:
        lo, hi = 0, nt
        best = (0, b"")
        while hi - lo > 256:
            mid = ((lo + hi) // 2) // 8 * 8
            if mid <= lo:
                break
            fb = comp(mid)
            if len(fb[1]) <= cap:
                lo, best = mid, fb
            else:
                hi = mid
        k = lo
        flag, blob = best
    extra = rcodes[ranks >= k] if len(ranks) else rcodes
    bcodes = np.concatenate([rest, extra]) if len(extra) else rest
    bbytes = tot - 8 - len(blob)
    bsize = bbytes * 8
    nh = 1
    if len(bcodes) and bsize > 0:
        nh = int(round(math.log(2) * bsize / len(bcodes)))
        nh = max(1, min(6, nh))
    hdr = (np.array([k], dtype="<u4").tobytes() + np.array([len(blob)], dtype="<u2").tobytes()
           + bytes([nh, flag]))
    bbits = np.zeros(max(bsize, 0), dtype=bool)
    if len(bcodes) and bsize > 0:
        h1 = (bcodes * np.uint64(HC)) >> np.uint64(32)
        h2 = ((bcodes * np.uint64(HC2)) >> np.uint64(32)) | np.uint64(1)
        for j in range(nh):
            pos = (h1 + np.uint64(j) * h2) % np.uint64(bsize)
            bbits[pos.astype(np.int64)] = True
    return hdr + blob + np.packbits(bbits, bitorder="little").tobytes()


_SUM = {}


def decode(summary):
    r = _SUM.get(summary)
    if r is None:
        k = int.from_bytes(summary[0:4], "little")
        L = int.from_bytes(summary[4:6], "little")
        nh = summary[6]
        flag = summary[7]
        if L:
            data = summary[8:8 + L]
            tb = bz2.decompress(data) if flag == 1 else zlib.decompress(data)
        else:
            tb = b""
        boff = 8 + L
        bsize = (len(summary) - boff) * 8
        r = (k, tb, boff, bsize, nh)
        _SUM[summary] = r
    return r


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    _, _, _, sset, tdict = parse(shared)
    k, tb, boff, bsize, nh = decode(summary)
    for i in range(len(query) - N + 1):
        c = int.from_bytes(query[i:i + N], "little")
        if c in sset:
            continue
        idx = tdict.get(c)
        if idx is not None and idx < k:
            if not (tb[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        if bsize <= 0:
            continue
        h1 = ((c * HC) & M64) >> 32
        h2 = (((c * HC2) & M64) >> 32) | 1
        for j in range(nh):
            p = (h1 + j * h2) % bsize
            if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END