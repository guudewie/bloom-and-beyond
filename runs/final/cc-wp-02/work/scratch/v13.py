import math, os
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
E = os.environ.get
STEP = int(E('STEP', 10))
STEPL = int(E('STEPL', 20))
STOP4 = float(E('STOP4', 0.65))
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



LOAD = float(E('LOAD', 0.93))
RMASK = (1 << 64) - 1
RBITS = float(E('RBITS', 4000))
RHI = float(E('RHI', 0.5))
RMIN = float(E('RMIN', 0.01))
RALPHA = float(E('RALPHA', 1.0))
LV0 = float(E('LV0', 0.2))
LQ = 250
RR = int(E('RR', 2))
MINBLOOM = int(E('MINBLOOM', 12000))
EDGES = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99, 2.0)


def hbits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def select(tab):
    g, gdf, (keys, df, occ, subdf, ns) = tab
    stop = g[gdf >= LV0]
    lev = np.minimum(np.floor(gdf[gdf >= LV0] * LQ), 254).astype(np.uint8) + 1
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
    used = np.zeros(len(keys), bool)
    used[take] = True
    rsel = (~used) & (ns >= 5) & (df < RHI) & (df >= RMIN)
    rval = np.where(rsel, occ.astype(float) ** RALPHA * rel, 0) / np.maximum(df, 1e-3)
    order = np.argsort(-rval)
    rtake = order[np.cumsum(df[order]) <= RBITS]
    rtake = rtake[rval[rtake] > 0]
    rd = np.setdiff1d(np.unique(keys[rtake]), np.concatenate(parts))
    head = np.array([len(stop), len(sizes)] + sizes + [len(rd)], '<u4')
    return (head.tobytes() + stop.astype('<u4').tobytes() + np.concatenate(parts).astype('<u4').tobytes()
            + rd.astype('<u4').tobytes() + lev.tobytes())


def parse(shared):
    k0 = int.from_bytes(shared[:4], 'little')
    a = np.frombuffer(shared[:len(shared) - k0], '<u4')
    k, nb = int(a[0]), int(a[1])
    sizes = a[2:2 + nb].astype(np.int64)
    nr = int(a[2 + nb])
    stop = a[3 + nb:3 + nb + k]
    off = 3 + nb + k
    bands = []
    for s in sizes:
        bands.append(a[off:off + s])
        off += s
    lev = np.frombuffer(shared, np.uint8)[len(shared) - k0:]
    return (stop, lev), bands, a[off:off + nr]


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
    stop, bands, rd = parse(shared)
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
            sk4, lev = stop
            at = np.minimum(np.searchsorted(sk4, t), len(sk4) - 1)
            l4 = np.where(sk4[at] == t, lev[at], 0)
            keep = ~hit
            k4, l4 = h[keep], l4[keep]
            k4, first = np.unique(k4, return_index=True)
            l4 = l4[first]
            bloom_keys = []
        elif len(rd):
            bloom_keys.append(h[member(rd, t)])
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
    m = bsize - 24
    rk = np.unique(np.concatenate(bloom_keys)) if bloom_keys else np.zeros(0, np.uint64)
    n0 = int((l4 == 0).sum())
    cap = LOAD * m - len(rk) - (RR - 1) * n0
    lam = 256
    if len(k4) > cap:
        cnt = np.bincount(l4.astype(np.int64), minlength=256)
        cum = np.cumsum(cnt)  # cum[x] = #keys with level <= x
        ok = np.flatnonzero(cum <= cap)
        lam = int(ok[-1]) + 1 if len(ok) else 1
        if lam > 1:
            k4, l4 = k4[l4 < lam], l4[l4 < lam]
    extra = [rehash(k4[l4 == 0], j) for j in range(1, RR)]
    keys = np.concatenate([k4, rk] + extra)
    tau = 256
    if len(keys) > LOAD * m:
        tau = int(256 * LOAD * m / len(keys))
        keys = keys[(keys >> np.uint64(56)) < np.uint64(tau)]
    return head + dbytes + bytes([tau - 1]) + int(lam).to_bytes(2, 'little') + ribbon(keys, m)


def rehash(h, j):
    x = (h + np.uint64(j * C2 & M64)) * np.uint64(C3)
    return x ^ (x >> np.uint64(31))


def rehash1(h, j):
    x = ((h + (j * C2 & M64)) * C3) & M64
    return x ^ (x >> 31)


def row_of(h, m):
    s = ((h & 0xFFFFFFFF) * (m - 63)) >> 32
    c = (((h ^ (h >> 29)) * C1) & RMASK) | 1
    return s, c


def ribbon(keys, m):
    hs = keys.astype(np.uint64)
    starts = (((hs & np.uint64(0xFFFFFFFF)) * np.uint64(m - 63)) >> np.uint64(32)).tolist()
    coefs = (((hs ^ (hs >> np.uint64(29))) * np.uint64(C1)) | np.uint64(1)).tolist()
    piv = [0] * m
    for s, c in zip(starts, coefs):
        while True:
            p = piv[s]
            if p == 0:
                piv[s] = c
                break
            c ^= p
            if c == 0:
                break
            i = (c & -c).bit_length() - 1
            s += i
            c >>= i
    rb = int.from_bytes(np.random.default_rng(12345).bytes(m // 8 + 1), 'little')
    bits = bytearray(m)
    win = 0
    for s in range(m - 1, -1, -1):
        win = (win << 1) & RMASK
        p = piv[s]
        if p:
            b = (p & win).bit_count() & 1
        else:
            b = (rb >> s) & 1
        if b:
            win |= 1
            bits[s] = 1
    return np.packbits(np.frombuffer(bytes(bits), np.uint8), bitorder='little').tobytes()


_SH = {}
_Q = {}
_P = {}


def _shared(shared):
    s = _SH.get(shared)
    if s is None:
        stop, bands, rd = parse(shared)
        index = {}
        off = 0
        for kb in bands:
            for i, v in enumerate(kb.tolist()):
                index[v] = off + i
            off += len(kb)
        s = (dict(zip(stop[0].tolist(), stop[1].tolist())), index, [len(b) for b in bands], frozenset(rd.tolist()))
        _SH[shared] = s
    return s


def _decode(summary, shared):
    stop, index, sizes, rd = _shared(shared)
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
    tau = summary[bstart] + 1
    lam = summary[bstart + 1] | (summary[bstart + 2] << 8)
    bstart += 3
    m = (len(summary) - bstart) * 8
    return dmap, bstart, m, tau, lam


def may_contain(summary, query, shared):
    q = _Q.get(query)
    if q is None:
        stop, index, sizes, rd = _shared(shared)
        di = set()
        bl = set()
        for n in LADDER:
            for h in q_hash(query, n):
                t = h >> 32
                i = index.get(t)
                if i is not None:
                    di.add(i)
                elif n == 4:
                    lv = stop.get(t, 0)
                    bl.add((h, lv))
                    if lv == 0:
                        for j in range(1, RR):
                            bl.add((rehash1(h, j), 0))
                elif t in rd:
                    bl.add((h, 0))
        q = ([(i >> 3, 1 << (i & 7)) for i in di], list(bl))
        _Q[query] = q
    p = _P.get(summary)
    if p is None:
        p = _decode(summary, shared)
        _P[summary] = p
    dmap, bstart, m, tau, lam = p
    for b, mk in q[0]:
        if not dmap[b] & mk:
            return False
    for h, lv in q[1]:
        if (h >> 56) >= tau or lv >= lam:
            continue
        s = ((h & 0xFFFFFFFF) * (m - 63)) >> 32
        c = (((h ^ (h >> 29)) * C1) & RMASK) | 1
        a = bstart + (s >> 3)
        x = int.from_bytes(summary[a:a + 9], 'little') >> (s & 7)
        if (x & c).bit_count() & 1:
            return False
    return True
