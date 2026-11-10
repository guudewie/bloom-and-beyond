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
    accQ = {L: [] for L in QLENS}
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
        rng = np.random.default_rng(i)
        nb = len(buf)
        if nb > 64:
            pos = rng.integers(0, nb - 17, NQP)
            pos = pos[(buf[pos] & 0xC0) != 0x80]
            for L in QLENS:
                ok = (buf[pos + L] & 0xC0) != 0x80
                p = pos[ok]
                cols = [hs[n][p[:, None] + np.arange(L - n + 1)] for n in LADDER if n <= L]
                accQ[L].append(np.concatenate(cols, axis=1))
        for k, n in enumerate(LADDER):
            u, idx, c = np.unique(hs[n], return_index=True, return_counts=True)
            if k == 0:
                accL[n].append((u, c, None, None))
            else:
                m = LADDER[k - 1]
                accL[n].append((u, c, hs[m][idx], hs[m][idx + n - m]))
    return finalize((acc4, accL, cnt, cntL, {L: np.concatenate(v) for L, v in accQ.items()}))


def collect_stats(partitions):
    return None


def finalize(stats):
    return select(tables(stats))


def tables(stats):
    acc4, accL, cnt, cntL, accQ = stats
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
    return g, c / cnt, cols, accQ



LOAD = float(E('LOAD', 0.93))
RMASK = (1 << 64) - 1
RBITS = float(E('RBITS', 4000))
RHI = float(E('RHI', 0.5))
RMIN = float(E('RMIN', 0.01))
RALPHA = float(E('RALPHA', 1.0))
NQP = int(E('NQP', 600))
QLENS = (6, 10, 16)
GW = tuple(float(x) for x in E('GW', '2,1,1').split(','))
BATCH = int(E('BATCH', 2000))
MINBLOOM = int(E('MINBLOOM', 12000))
EDGES = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99, 2.0)


def hbits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def ef_cost(df):
    q = np.maximum(np.minimum(df, 1 - df), 0.002)
    return q * (2.2 + np.log2(1 / q))


def greedy(tab):
    g, gdf, (keys, df, occ, subdf, ns), accQ = tab
    o = np.argsort(keys, kind='stable')
    skeys, sdf, sns = keys[o], df[o], ns[o]
    QI, FK, C, IS4 = [], [], [], []
    W = []
    q0 = 0
    for L in QLENS:
        F = accQ[L]
        nq = len(F)
        lens = np.concatenate([np.full(L - n + 1, n) for n in LADDER if n <= L])
        at = np.minimum(np.searchsorted(skeys, F), len(skeys) - 1)
        found = skeys[at] == F
        fdf = np.where(found, sdf[at], 0.003)
        full = lens == L
        dq = fdf[:, full][:, 0] if full.any() else np.zeros(nq)
        grp = np.where(dq > 0.2, 2, np.where(dq > 0.01, 1, 0))
        w = np.zeros(nq)
        for gi in range(3):
            m = grp == gi
            if m.sum():
                w[m] = GW[gi] / m.sum()
        cov = np.clip((1 - fdf) / np.maximum(1 - dq, 1e-3)[:, None], 0, 1)
        QI.append(np.repeat(np.arange(q0, q0 + nq), F.shape[1]))
        FK.append(np.where(found, at, -1).ravel())
        C.append(cov.ravel())
        IS4.append(np.broadcast_to(lens == 4, F.shape).ravel())
        W.append(w)
        q0 += nq
    qi = np.concatenate(QI); fk = np.concatenate(FK); c = np.concatenate(C); is4 = np.concatenate(IS4)
    w = np.concatenate(W)
    # baseline: 4-grams below STOP4 in ribbon at FP 1/2
    base = is4 & ((fk < 0) | (sdf[np.maximum(fk, 0)] < STOP4))
    rem = np.ones(q0)
    np.multiply.at(rem, qi[base], 1 - 0.5 * c[base])
    cand = (fk >= 0) & ~base & (c > 0)
    qi, fk, c = qi[cand], fk[cand], c[cand]
    sorder = np.argsort(fk, kind='stable')
    qi, fk, c = qi[sorder], fk[sorder], c[sorder]
    nf = len(skeys)
    kcnt = np.bincount(fk, minlength=nf)
    starts = np.concatenate([[0], np.cumsum(kcnt)])
    socc = occ[o].astype(float)
    scale = np.zeros(nf)
    for n in LADDER:
        mn = sns == n
        tot = socc[mn & (kcnt > 0)].sum()
        if tot > 0:
            scale[mn] = kcnt[mn].sum() / tot
    adj = np.where(kcnt > 0, socc * scale / np.maximum(kcnt, 1), 0)
    costD = ef_cost(sdf) + 0.005
    rok = (sns >= 5) & (sdf < RHI)
    costR = np.where(rok, sdf / LOAD + 0.005, np.inf)
    chosen = np.zeros(nf, np.int8)
    bD, bR = DBITS, RBITS
    wq = w
    for it in range(200):
        gain = np.bincount(fk, weights=wq[qi] * rem[qi] * c, minlength=nf) * adj
        rD = gain / costD if bD > 0 else np.zeros(nf)
        rR = 0.5 * gain / costR if bR > 0 else np.zeros(nf)
        r = np.maximum(rD, rR)
        r[chosen != 0] = 0
        top = np.argsort(-r)[:BATCH]
        top = top[r[top] > 0]
        if len(top) == 0:
            break
        optD = rD[top] >= rR[top]
        fitD = optD & (np.cumsum(np.where(optD, costD[top], 0)) <= bD)
        fitR = ~optD & (np.cumsum(np.where(optD, 0, costR[top])) <= bR)
        if not (fitD.any() or fitR.any()):
            break
        top_d, top_r = top[fitD], top[fitR]
        chosen[top_d] = 1
        chosen[top_r] = 2
        bD -= costD[top_d].sum()
        bR -= costR[top_r].sum()
        if not fitD.all() and optD.any():
            bD = min(bD, 0) if not fitD[optD].any() else bD
        for sel, eff in ((top_d, 1.0), (top_r, 0.5)):
            if len(sel) == 0:
                continue
            idx = np.concatenate([np.arange(starts[f], starts[f + 1]) for f in sel])
            np.multiply.at(rem, qi[idx], 1 - eff * c[idx])
        if (~fitD & optD).any():
            bD = 0
        if (~fitR & ~optD).any():
            bR = 0
    return skeys, sdf, chosen


def select(tab):
    g, gdf = tab[0], tab[1]
    stop = g[gdf >= STOP4]
    skeys, sdf, chosen = greedy(tab)
    take = np.flatnonzero(chosen == 1)
    band = np.searchsorted(EDGES, sdf[take], side='right') - 1
    parts = []
    sizes = []
    for b in range(len(EDGES) - 1):
        kb = np.unique(skeys[take[band == b]])
        parts.append(kb)
        sizes.append(len(kb))
    allD = np.concatenate(parts)
    rd = np.setdiff1d(np.unique(skeys[chosen == 2]), allD)
    # keys can repeat across lengths (32-bit collisions): keep each in one band only
    seen = set()
    for b in range(len(parts)):
        kb = parts[b]
        keep = np.array([k not in seen for k in kb.tolist()], bool) if len(kb) else np.zeros(0, bool)
        parts[b] = kb[keep]
        seen.update(parts[b].tolist())
        sizes[b] = len(parts[b])
    head = np.array([len(stop), len(sizes)] + sizes + [len(rd)], '<u4')
    return (head.tobytes() + stop.astype('<u4').tobytes() + np.concatenate(parts).astype('<u4').tobytes()
            + rd.astype('<u4').tobytes())


def parse(shared):
    a = np.frombuffer(shared, '<u4')
    k, nb = int(a[0]), int(a[1])
    sizes = a[2:2 + nb].astype(np.int64)
    nr = int(a[2 + nb])
    stop = a[3 + nb:3 + nb + k]
    off = 3 + nb + k
    bands = []
    for s in sizes:
        bands.append(a[off:off + s])
        off += s
    return stop, bands, a[off:off + nr]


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
            bloom_keys = [h[~member(stop, t) & ~hit]]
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
    m = bsize - 8
    keys = np.unique(np.concatenate(bloom_keys))
    tau = 256
    if len(keys) > LOAD * m:
        tau = int(256 * LOAD * m / len(keys))
        keys = keys[(keys >> np.uint64(56)) < np.uint64(tau)]
    return head + dbytes + bytes([tau - 1]) + ribbon(keys, m)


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
        s = (frozenset(stop.tolist()), index, [len(b) for b in bands], frozenset(rd.tolist()))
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
    bstart += 1
    m = (len(summary) - bstart) * 8
    return dmap, bstart, m, tau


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
                    if t not in stop:
                        bl.add(h)
                elif t in rd:
                    bl.add(h)
        q = ([(i >> 3, 1 << (i & 7)) for i in di], list(bl))
        _Q[query] = q
    p = _P.get(summary)
    if p is None:
        p = _decode(summary, shared)
        _P[summary] = p
    dmap, bstart, m, tau = p
    for b, mk in q[0]:
        if not dmap[b] & mk:
            return False
    for h in q[1]:
        if (h >> 56) >= tau:
            continue
        s = ((h & 0xFFFFFFFF) * (m - 63)) >> 32
        c = (((h ^ (h >> 29)) * C1) & RMASK) | 1
        a = bstart + (s >> 3)
        x = int.from_bytes(summary[a:a + 9], 'little') >> (s & 7)
        if (x & c).bit_count() & 1:
            return False
    return True
