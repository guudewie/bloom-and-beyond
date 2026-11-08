# EVOLVE-BLOCK-START
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.9
VMAX = 250000
VMIN_FRAC = 0.002
TRACK_CAP_FRAC = 0.65
HC = 0x9E3779B97F4A7C15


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
    rcodes = np.zeros(0, dtype=np.uint64)
    if nt and len(codes):
        at = np.minimum(np.searchsorted(trs, codes), nt - 1)
        hit = trs[at] == codes
        ranks = trank[at[hit]]
        rest = codes[~hit]
        rcodes = codes[hit]
    full = np.zeros(max(nt, 1), dtype=bool)
    if len(ranks):
        full[ranks] = True
    cap = int(tot * TRACK_CAP_FRAC)

    def comp(k):
        if k == 0:
            return b""
        return zlib.compress(np.packbits(full[:k], bitorder="little").tobytes(), 9)

    k = nt
    blob = comp(k) if nt else b""
    if len(blob) > cap:
        lo, hi = 0, nt
        best = b""
        while hi - lo > 256:
            mid = ((lo + hi) // 2) // 8 * 8
            if mid <= lo:
                break
            b = comp(mid)
            if len(b) <= cap:
                lo, best = mid, b
            else:
                hi = mid
        k, blob = lo, best
    extra = rcodes[ranks >= k] if len(ranks) else rcodes
    bcodes = np.concatenate([rest, extra]) if len(extra) else rest
    hdr = np.array([k], dtype="<u4").tobytes() + np.array([len(blob)], dtype="<u2").tobytes()
    bbytes = tot - len(hdr) - len(blob)
    bsize = bbytes * 8
    bbits = np.zeros(max(bsize, 0), dtype=bool)
    if len(bcodes) and bsize > 0:
        pos = ((bcodes * np.uint64(HC)) >> np.uint64(32)) % np.uint64(bsize)
        bbits[pos.astype(np.int64)] = True
    return hdr + blob + np.packbits(bbits, bitorder="little").tobytes()


_SUM = {}


def decode(summary):
    r = _SUM.get(summary)
    if r is None:
        k = int.from_bytes(summary[0:4], "little")
        L = int.from_bytes(summary[4:6], "little")
        tb = zlib.decompress(summary[6:6 + L]) if L else b""
        boff = 6 + L
        bsize = (len(summary) - boff) * 8
        r = (k, tb, boff, bsize)
        _SUM[summary] = r
    return r


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    _, _, _, sset, tdict = parse(shared)
    k, tb, boff, bsize = decode(summary)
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
        p = (((c * HC) % (1 << 64)) >> 32) % bsize
        if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
