import math, os
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
E = os.environ.get
STEP = int(E('STEP', 10))
STEPL = int(E('STEPL', 20))
STOP4 = float(E('STOP4', 0.5))
LADDER = tuple(int(x) for x in E('LADDER', '4,5,6,7,8,10,12,16').split(','))
DMIN = float(E('DMIN', 0.05))
DBITS = float(E('DBITS', 25000))
ALPHA = float(E('ALPHA', 1.0))
BETA = float(E('BETA', 0.0))
T1 = float(E('T1', 0.05))
KHI = int(E('KHI', 1))
KLO = int(E('KLO', 2))
M64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
C3 = 0x165667B19E3779F9


def gram_hash(buf, n):
    w = max(len(buf) - n + 1, 0)
    lo = np.zeros(w, dtype=np.uint64)
    for j in range(min(n, 8)):
        lo |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    h = lo * np.uint64(C1) + np.uint64(n * C3 & M64)
    if n > 8:
        hi = np.zeros(w, dtype=np.uint64)
        for j in range(8, n):
            hi |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * (j - 8))
        h = h ^ (hi * np.uint64(C2))
    h ^= h >> np.uint64(29)
    h *= np.uint64(C2)
    h ^= h >> np.uint64(32)
    return h


def q_hash(q, n):
    out = []
    for i in range(len(q) - n + 1):
        lo = int.from_bytes(q[i:i + min(n, 8)], 'little')
        h = (lo * C1 + (n * C3 & M64)) & M64
        if n > 8:
            hi = int.from_bytes(q[i + 8:i + n], 'little')
            h ^= (hi * C2) & M64
        h ^= h >> 29
        h = (h * C2) & M64
        h ^= h >> 32
        out.append(h)
    return out


def h32(h):
    return (h >> np.uint64(32)).astype(np.uint32)


def lookup(keys, vals, x):
    at = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
    ok = keys[at] == x
    return np.where(ok, vals[at], 0)


def train(partitions):
    acc4 = []
    accL = {n: [] for n in LADDER}
    cnt = cntL = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, dtype=np.uint8)
        acc4.append(np.unique(h32(gram_hash(buf, 4))))
        if i % STEPL:
            continue
        cntL += 1
        prev = None
        hs = {n: h32(gram_hash(buf, n)) for n in LADDER}
        for k, n in enumerate(LADDER):
            u, idx, c = np.unique(hs[n], return_index=True, return_counts=True)
            if k == 0:
                accL[n].append((u, c, None, None))
            else:
                m = LADDER[k - 1]
                accL[n].append((u, c, hs[m][idx], hs[m][idx + n - m]))
    return finalize((acc4, accL, cnt, cntL))


def collect_stats(partitions):
    return None


def finalize(stats):
    return select(tables(stats))


def tables(stats):
    acc4, accL, cnt, cntL = stats
    g, c = np.unique(np.concatenate(acc4), return_counts=True)
    cand = []
    prevkeys = prevdf = None
    for k, n in enumerate(LADDER):
        u = np.concatenate([a[0] for a in accL[n]])
        oc = np.concatenate([a[1] for a in accL[n]])
        order = np.argsort(u, kind='stable')
        u = u[order]; oc = oc[order]
        starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
        keys = u[starts]
        df = np.diff(np.r_[starts, len(u)]) / cntL
        occ = np.add.reduceat(oc.astype(np.int64), starts)
        if k == 0:
            subdf = np.ones(len(keys))
        else:
            pre = np.concatenate([a[2] for a in accL[n]])[order][starts]
            suf = np.concatenate([a[3] for a in accL[n]])[order][starts]
            subdf = np.minimum(lookup(prevkeys, prevdf, pre), lookup(prevkeys, prevdf, suf))
        prevkeys, prevdf = keys, df
        sel = df >= 0.01
        cand.append((keys[sel], df[sel], occ[sel], subdf[sel], np.full(sel.sum(), n, np.int8)))
    cols = [np.concatenate([c[i] for c in cand]) for i in range(5)]
    return g, c / cnt, cols



NBB = 20
RFRAC = float(E('RFRAC', 0.3))
KR = int(E('KR', 2))
KM = int(E('KM', 1))
MINBLOOM = int(E('MINBLOOM', 12000))
EDGES = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99, 2.0)


def hbits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def select(tab):
    g, gdf, (keys, df, occ, subdf, ns) = tab
    cl = np.where(gdf >= STOP4, 2, np.where(gdf >= T1, 1, 0)).astype(np.uint8)
    ct = np.zeros(1 << NBB, np.uint8)
    np.maximum.at(ct, (g >> (32 - NBB)).astype(np.int64), cl)
    stop = np.packbits(np.unpackbits(ct[:, None], axis=1, bitorder='little')[:, :2].ravel(), bitorder='little').view('<u4')
    sel = df >= DMIN
    rel = np.clip((subdf - df) / np.maximum(1 - df, 1e-9), 0, 1)
    q = np.maximum(np.minimum(df, 1 - df), 0.002)
    cost = q * (2.2 + np.log2(1 / np.maximum(q, 1e-6)))
    val = np.where(sel, occ.astype(float) ** ALPHA * rel * (1 - df) ** BETA, 0) / cost
    order = np.argsort(-val)
    take = order[np.cumsum(cost[order]) <= DBITS]
    take = take[val[take] > 0]
    _, first = np.unique(keys[take], return_index=True)
    take = take[np.sort(first)]
    band = np.searchsorted(EDGES, df[take], side='right') - 1
    parts = []
    sizes = []
    for b in range(len(EDGES) - 1):
        kb = np.unique(keys[take[band == b]])
        parts.append(kb)
        sizes.append(len(kb))
    head = np.array([len(stop), len(sizes)] + sizes, '<u4')
    return head.tobytes() + stop.astype('<u4').tobytes() + np.concatenate(parts).astype('<u4').tobytes()


def parse(shared):
    a = np.frombuffer(shared, '<u4')
    k, nb = int(a[0]), int(a[1])
    sizes = a[2:2 + nb].astype(np.int64)
    stop = np.unpackbits(a[2 + nb:2 + nb + k].view(np.uint8), bitorder='little').reshape(-1, 2)
    stop = stop[:, 0] + 2 * stop[:, 1]
    off = 2 + nb + k
    bands = []
    for s in sizes:
        bands.append(a[off:off + s])
        off += s
    return stop, bands


def member(sorted_arr, x):
    if len(sorted_arr) == 0:
        return np.zeros(len(x), bool)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x


def ef_encode(vals, universe):
    """Elias-Fano bits (bool array) of a sorted int array."""
    n = len(vals)
    if n == 0:
        return np.zeros(0, bool)
    l = max(0, int(math.floor(math.log2(max(universe, 1) / n)))) if universe > n else 0
    low = np.zeros((n, l), bool)
    for j in range(l):
        low[:, j] = (vals >> j) & 1
    high = (vals >> l) + np.arange(n)
    up = np.zeros(int(high[-1]) + 1, bool)
    up[high] = True
    return np.concatenate([low.ravel(), up])


def ef_decode(bits, start, n, universe):
    """returns (values, next bit offset)"""
    if n == 0:
        return np.zeros(0, np.int64), start
    l = max(0, int(math.floor(math.log2(max(universe, 1) / n)))) if universe > n else 0
    low = bits[start:start + n * l].reshape(n, l).astype(np.int64) if l else np.zeros((n, 0), np.int64)
    lowv = (low << np.arange(l)).sum(1) if l else np.zeros(n, np.int64)
    s = start + n * l
    maxlen = n + (universe >> l) + 1
    ones = np.flatnonzero(bits[s:s + maxlen])[:n]
    high = ones - np.arange(n)
    return (high << l) | lowv, s + int(ones[-1]) + 1


def build(text, shared):
    stop, bands = parse(shared)
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    buf = np.frombuffer(text, dtype=np.uint8)
    allk = np.concatenate(bands)
    order = np.argsort(allk, kind='stable')
    sk = allk[order]
    pres = np.zeros(len(allk) + 1, bool)
    for n in LADDER:
        h = gram_hash(buf, n)
        t = h32(h)
        if len(sk):
            at = np.minimum(np.searchsorted(sk, t), len(sk) - 1)
            hit = sk[at] == t
            pres[order[at[hit]]] = True
        else:
            hit = np.zeros(len(t), bool)
        if n == 4:
            c4 = stop[(t >> (32 - NBB)).astype(np.int64)]
            rare_keys = h[(c4 == 0) & ~hit]
            mid_keys = h[(c4 == 1) & ~hit]
    present = []
    off = 0
    for kb in bands:
        present.append(pres[off:off + len(kb)])
        off += len(kb)
    counts = []
    chunks = []
    for b, kb in enumerate(bands):
        inv = EDGES[b] >= 0.5
        idx = np.flatnonzero(~present[b] if inv else present[b])
        counts.append(len(idx))
        chunks.append(ef_encode(idx, len(kb)))
    while True:
        dbits = np.concatenate(chunks) if chunks else np.zeros(0, bool)
        used = 4 * len(bands) + (len(dbits) + 7) // 8
        bsize = total - used * 8
        if bsize >= MINBLOOM or max([len(c) for c in chunks] + [0]) == 0:
            break
        b = int(np.argmax([len(c) for c in chunks]))
        chunks[b] = np.zeros(0, bool)
        counts[b] = 0xFFFFFFFF
    head = np.array(counts, '<u4').tobytes()
    dbytes = np.packbits(dbits, bitorder='little').tobytes()
    bloom = np.zeros(bsize, bool)
    r = int(bsize * RFRAC)
    for keys, k, base, size in ((rare_keys, KR, 0, r), (mid_keys, KM, r, bsize - r)):
        for j in range(k):
            hj = keys if j == 0 else (keys * np.uint64((C1 + 2 * j) & M64)) >> np.uint64(32)
            p = base + (((hj & np.uint64(0xFFFFFFFF)) * np.uint64(size)) >> np.uint64(32)).astype(np.int64)
            bloom[p] = True
    return head + dbytes + np.packbits(bloom, bitorder='little').tobytes()


_SH = {}
_Q = {}
_P = {}


def _shared(shared):
    s = _SH.get(shared)
    if s is None:
        stop, bands = parse(shared)
        index = {}
        off = 0
        for kb in bands:
            for i, v in enumerate(kb.tolist()):
                index[v] = off + i
            off += len(kb)
        s = (stop, index, [len(b) for b in bands])
        _SH[shared] = s
    return s


def _decode(summary, shared):
    stop, index, sizes = _shared(shared)
    nb = len(sizes)
    counts = np.frombuffer(summary[:4 * nb], '<u4')
    bits = np.unpackbits(np.frombuffer(summary, np.uint8)[4 * nb:], bitorder='little')
    pos = 0
    pres = []
    for b in range(nb):
        if counts[b] == 0xFFFFFFFF:
            pres.append(np.ones(sizes[b], bool))
            continue
        vals, pos = ef_decode(bits, pos, int(counts[b]), sizes[b])
        if EDGES[b] >= 0.5:
            m = np.ones(sizes[b], bool)
            m[vals] = False
        else:
            m = np.zeros(sizes[b], bool)
            m[vals] = True
        pres.append(m)
    dmap = np.packbits(np.concatenate(pres), bitorder='little').tobytes()
    bstart = 4 * nb + (pos + 7) // 8
    bsize = (len(summary) - bstart) * 8
    return dmap, bstart, bsize


def may_contain(summary, query, shared):
    q = _Q.get(query)
    if q is None:
        stop, index, sizes = _shared(shared)
        di = set()
        bl = set()
        for n in LADDER:
            for h in q_hash(query, n):
                t = h >> 32
                i = index.get(t)
                if i is not None:
                    di.add(i)
                elif n == 4:
                    c4 = int(stop[t >> (32 - NBB)])
                    if c4 < 2:
                        for j in range(KR if c4 == 0 else KM):
                            hj = h if j == 0 else ((h * ((C1 + 2 * j) & M64)) & M64) >> 32
                            bl.add((c4, hj & 0xFFFFFFFF))
        q = ([(i >> 3, 1 << (i & 7)) for i in di], list(bl))
        _Q[query] = q
    p = _P.get(summary)
    if p is None:
        p = _decode(summary, shared)
        _P[summary] = p
    dmap, bstart, bsize = p
    for b, m in q[0]:
        if not dmap[b] & m:
            return False
    r = int(bsize * RFRAC)
    for c4, h in q[1]:
        x = (h * r) >> 32 if c4 == 0 else r + ((h * (bsize - r)) >> 32)
        if not summary[bstart + (x >> 3)] >> (x & 7) & 1:
            return False
    return True
