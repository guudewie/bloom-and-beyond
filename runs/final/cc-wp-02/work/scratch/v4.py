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
K = int(E('K', 20000))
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


def select(tab):
    g, gdf, (keys, df, occ, subdf, ns) = tab
    stop = g[gdf >= STOP4]
    mid = g[(gdf < STOP4) & (gdf >= T1)]
    sel = df >= DMIN
    rel = np.clip((subdf - df) / np.maximum(1 - df, 1e-9), 0, 1)
    val = np.where(sel, occ.astype(float) ** ALPHA * rel * (1 - df) ** BETA, 0)
    top = np.argsort(-val)[:K]
    top = top[val[top] > 0]
    dkeys = np.unique(keys[top])
    return (np.array([len(stop), len(mid), len(dkeys)], '<u4').tobytes() + stop.astype('<u4').tobytes()
            + mid.astype('<u4').tobytes() + dkeys.astype('<u4').tobytes())


def _old(stats):
    acc4, accL, cnt, cntL = stats
    g, c = np.unique(np.concatenate(acc4), return_counts=True)
    stop = g[c >= math.ceil(STOP4 * cnt)]
    mid = g[(c < math.ceil(STOP4 * cnt)) & (c >= T1 * cnt)]
    # long-gram stats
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
        sel = df >= DMIN
        rel = np.clip((subdf - df) / np.maximum(1 - df, 1e-9), 0, 1)
        val = occ.astype(float) ** ALPHA * rel * (1 - df) ** BETA
        cand.append((val[sel], keys[sel], np.full(sel.sum(), n)))
        prevkeys, prevdf = keys, df
    val = np.concatenate([c[0] for c in cand]); keys = np.concatenate([c[1] for c in cand]); ns = np.concatenate([c[2] for c in cand])
    top = np.argsort(-val)[:K]
    top = top[val[top] > 0]
    dkeys = keys[top]  # h32 already includes length in hash
    dkeys = np.unique(dkeys)
    return (np.array([len(stop), len(mid), len(dkeys)], '<u4').tobytes() + stop.astype('<u4').tobytes()
            + mid.astype('<u4').tobytes() + dkeys.astype('<u4').tobytes())


def parse(shared):
    a = np.frombuffer(shared, '<u4')
    k, m, d = int(a[0]), int(a[1]), int(a[2])
    return a[3:3 + k], a[3 + k:3 + k + m], a[3 + k + m:3 + k + m + d]


def member(sorted_arr, x):
    if len(sorted_arr) == 0:
        return np.zeros(len(x), bool)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x


def sizes(shared):
    stop, mid, dk = parse(shared)
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    dbits = (len(dk) + 7) // 8 * 8
    return dbits, total - dbits


def build(text, shared):
    stop, mid, dk = parse(shared)
    dbits, bsize = sizes(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    dmap = np.zeros(dbits, bool)
    bloom = np.zeros(bsize, bool)
    for n in LADDER:
        h = np.unique(gram_hash(buf, n))
        t = h32(h)
        if len(dk):
            at = np.minimum(np.searchsorted(dk, t), len(dk) - 1)
            hit = dk[at] == t
            dmap[at[hit]] = True
        if n == 4:
            keep = ~member(stop, t)
            ism = member(mid, t)
            for kk, sel in ((KHI, keep & ism), (KLO, keep & ~ism)):
                hb = h[sel]
                for j in range(kk):
                    p = (((hb ^ np.uint64(j * C1 & M64)) * np.uint64(C3)) >> np.uint64(32)) % np.uint64(bsize)
                    bloom[p.astype(np.int64)] = True
    return np.packbits(np.concatenate([dmap, bloom]), bitorder='little').tobytes()


_SH = {}
_Q = {}


def may_contain(summary, query, shared):
    key = (query, shared)
    pos = _Q.get(key)
    if pos is None:
        if shared not in _SH:
            stop, mid, dk = parse(shared)
            _SH[shared] = (frozenset(stop.tolist()), frozenset(mid.tolist()), {v: i for i, v in enumerate(dk.tolist())})
        stop, mid, dk = _SH[shared]
        dbits, bsize = sizes(shared)
        pos = set()
        for n in LADDER:
            for h in q_hash(query, n):
                t = h >> 32
                i = dk.get(t)
                if i is not None:
                    pos.add(i)
                if n == 4 and t not in stop:
                    for j in range(KHI if t in mid else KLO):
                        pos.add(dbits + ((((h ^ (j * C1 & M64)) * C3) & M64) >> 32) % bsize)
        pos = [(p >> 3, 1 << (p & 7)) for p in pos]
        _Q[key] = pos
    for b, m in pos:
        if not summary[b] & m:
            return False
    return True
