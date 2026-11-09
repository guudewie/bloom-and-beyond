import math, os, zlib
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
_E = os.environ.get
STEP = int(_E('STEP', 20))
D_LENGTHS = tuple(int(x) for x in _E('DL', '6,10,16').split(','))
BLOOM_N = int(_E('BN', 4))
STOP_DF = float(_E('STOP', 0.7))
MW = float(_E('MW', 1))
RW = float(_E('RW', 1))
MINBLOOM = int(_E('MINB', 2500))
DLO = float(_E('DLO', 0.1))
VT = float(_E('VT', 5e-5))
EPS = float(_E('EPS', 0.08))
DB = float(_E('DB', 12000))
W4 = float(_E('W4', 1.0))
RHO = float(_E('RHO', 0.55))
NBANDS = int(_E('NB', 16))
P = 0x100000001B3
M64 = (1 << 64) - 1
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB
ALL_LENGTHS = tuple(sorted(set(int(x) for x in _E('CAND', '6,8,10,12,16').split(',')) | {BLOOM_N}))


def hashes(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.full(w, n, dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(P) + buf[j:j + w]
    h ^= h >> np.uint64(31)
    h *= np.uint64(C1)
    h ^= h >> np.uint64(29)
    h *= np.uint64(C2)
    h ^= h >> np.uint64(32)
    return h


def py_hash(q, n):
    h = n
    for b in q:
        h = (h * P + b) & M64
    h ^= h >> 31
    h = (h * C1) & M64
    h ^= h >> 29
    h = (h * C2) & M64
    h ^= h >> 32
    return h


def key32(h):
    return (h >> np.uint64(32)).astype(np.uint32)


def ent(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


QLENS = (6, 10, 16)
CAND = tuple(int(x) for x in _E('CAND', '6,8,10,12,16').split(','))
NSAMP = int(_E('NSAMP', 3000))
QEND = int(_E('QEND', 1200))
QSTEP = int(_E('QSTEP', 4))
DSTEP = int(_E('DSTEP', 6))


def train(partitions) -> bytes:
    lens = tuple(sorted(set(CAND) | set(QLENS) | {BLOOM_N}))
    samp = {L: {n: [] for n in CAND if n <= L} for L in QLENS}
    qsamp = {L: [] for L in QLENS}
    rng = np.random.default_rng(12345)
    tabk = None
    tabc = None
    per4 = []
    cnt = 0
    for i, text in enumerate(partitions):
        if i < QEND:
            if i % QSTEP:
                continue
        elif (i - QEND) % DSTEP:
            continue
        buf8 = np.frombuffer(text, dtype=np.uint8)
        buf = buf8.astype(np.uint64)
        if i < QEND:
            hs = {n: key32(hashes(buf, n)) for n in lens}
            cont = (buf8 & 0xC0) == 0x80
            for L in QLENS:
                if len(buf) <= L + 1:
                    continue
                st = rng.integers(0, len(buf) - L, NSAMP)
                ok = ~cont[st] & ~cont[st + L]
                st = st[ok]
                qsamp[L].append(hs[L][st])
                for n in CAND:
                    if n > L:
                        continue
                    idx = st[:, None] + np.arange(L - n + 1)[None, :]
                    samp[L][n].append(hs[n][idx])
            continue
        if tabk is None:
            tabk, tabc = {}, {}
            for n in lens:
                parts = [np.concatenate(qsamp[n])] if n in QLENS else []
                for L in QLENS:
                    if n in samp[L]:
                        parts.append(np.concatenate(samp[L][n]).ravel())
                tabk[n] = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.uint32)
                tabc[n] = np.zeros(len(tabk[n]), np.int32)
        cnt += 1
        for n in lens:
            u = np.unique(key32(hashes(buf, n)))
            if n == BLOOM_N:
                per4.append(u)
            tk = tabk[n]
            if len(tk) == 0:
                continue
            pos = np.searchsorted(tk, u)
            okk = pos < len(tk)
            pos2 = pos[okk]
            m = tk[pos2] == u[okk]
            tabc[n][pos2[m]] += 1
    tables = {n: (tabk[n], tabc[n] / cnt) for n in lens}
    k4, df4 = np.unique(np.concatenate(per4), return_counts=True)
    stop = k4[df4 / cnt >= STOP_DF]

    def dfof(n, keys):
        k, d = tables[n]
        at = np.minimum(np.searchsorted(k, keys), len(k) - 1)
        return np.where(k[at] == keys, d[at], 0.0)

    vk, vv, vd, vq, vn = [], [], [], [], []
    qbase = 0
    qw = []
    for L in QLENS:
        if not qsamp[L]:
            continue
        qk = np.concatenate(qsamp[L])
        qk, qidx, qcnt = np.unique(qk, return_index=True, return_counts=True)
        sub = {n: np.concatenate(samp[L][n])[qidx] for n in CAND if n <= L}
        samp[L] = None
        dq = dfof(L, qk)
        groups = np.where(dq <= 0.01, 0, np.where(dq <= 0.2, 1, 2))
        for gi, gw in ((0, RW), (1, MW), (2, 1.0)):
            sel = groups == gi
            nq = int(sel.sum())
            if nq == 0:
                continue
            qids = qbase + np.arange(nq)
            qbase += nq
            qw.append(gw * qcnt[sel] / qcnt[sel].sum())
            for n in CAND:
                if n > L:
                    continue
                keys = sub[n][sel]
                dg = dfof(n, keys.ravel()).reshape(keys.shape)
                c = np.clip((1 - dg) / np.maximum(1 - dq[sel][:, None], 1e-3), 0, 1)
                if n == BLOOM_N:
                    c = c * W4
                vk.append(keys.ravel()); vv.append(c.ravel().astype(np.float32)); vd.append(dg.ravel().astype(np.float32))
                vq.append(np.repeat(qids.astype(np.int32), keys.shape[1]))
                vn.append(np.full(keys.size, n, np.int8))
    vk = np.concatenate(vk); vv = np.concatenate(vv); vd = np.concatenate(vd); vq = np.concatenate(vq)
    qw = np.concatenate(qw)
    vn = np.concatenate(vn)
    bvn, bvd, bvq, bvv = vn, vd, vq, vv
    m = (vv > 0) & (vd >= DLO)
    vk, vv, vd, vq = vk[m], vv[m], vd[m], vq[m]
    ck, inv = np.unique(vk, return_inverse=True)
    cdf = np.zeros(len(ck)); cdf[inv] = vd
    cost = ent(cdf) + EPS
    resid = np.ones(qbase)
    if RHO < 1:
        b4 = (bvn == BLOOM_N) & (bvd < STOP_DF)
        np.multiply.at(resid, bvq[b4], 1 - bvv[b4] * (1 - RHO))
    chosen = np.zeros(len(ck), bool)
    for thr in np.geomspace(1e-2, 1e-6, 121):
        gain = vv * resid[vq] * qw[vq]
        val = np.bincount(inv, weights=gain, minlength=len(ck))
        new = (val / cost >= thr) & ~chosen
        if cost[chosen].sum() + cost[new].sum() > DB:
            break
        chosen |= new
        sp = new[inv]
        np.multiply.at(resid, vq[sp], 1 - vv[sp])
    keep = chosen
    if _E('DBG'): print('D', keep.sum(), 'cost', cost[keep].sum(), 'stop', len(stop))
    ck = ck[keep]; cdf = cdf[keep]
    band = np.minimum((cdf * NBANDS).astype(np.int64), NBANDS - 1)
    order = np.lexsort((ck, band))
    ck = ck[order]; band = band[order]
    sizes = np.bincount(band, minlength=NBANDS)
    stop = np.setdiff1d(stop, ck)
    blob = (np.array([len(stop)] + sizes.tolist(), dtype='<u4').tobytes()
            + stop.astype('<u4').tobytes() + ck.astype('<u4').tobytes())
    return zlib.compress(blob, 9)


_SH = {}


def parse(shared):
    r = _SH.get(shared)
    if r is None:
        blob = zlib.decompress(shared)
        head = np.frombuffer(blob[:4 * (NBANDS + 1)], '<u4')
        ns = int(head[0]); sizes = [int(x) for x in head[1:]]
        off = 4 * (NBANDS + 1)
        s = np.frombuffer(blob[off:off + 4 * ns], '<u4'); off += 4 * ns
        d = np.frombuffer(blob[off:], '<u4')
        dorder = np.argsort(d, kind='stable')
        bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        r = dict(s=s, sset=frozenset(s.tolist()), d=d, dsorted=d[dorder], dorder=dorder,
                 dmap={int(x): i for i, x in enumerate(d.tolist())}, sizes=sizes,
                 budget=bits // 8, plans={}, dec={})
        _SH[shared] = r
    return r


def rice_k(N, n):
    if n == 0:
        return 0
    return max(0, int(math.floor(math.log2(max(1.0, (N - n) / n * 0.69)))))


def encode_bits(bm, sizes, limit=1 << 30):
    """bm: bool array over D. Returns header bytes + bool bitstream."""
    head = []
    stream = []
    start = 0
    used = 0
    for N in sizes:
        seg = bm[start:start + N]
        start += N
        ones = int(seg.sum())
        flip = ones > N // 2
        pos = np.flatnonzero(~seg if flip else seg)
        n = len(pos)
        if n == 0:
            head.append(0x8000 if flip else 0)
            continue
        k = rice_k(N, n)
        gaps = np.diff(np.concatenate(([-1], pos))) - 1
        q = gaps >> k
        cost = n * k + int(q.sum()) + n
        if used + cost > limit:
            head.append(0x8000)
            continue
        used += cost
        head.append(n | (0x8000 if flip else 0))
        if k:
            r = ((gaps[:, None] >> np.arange(k)) & 1).astype(bool).ravel()
            stream.append(r)
        u = np.zeros(int(q.sum()) + n, dtype=bool)
        u[np.cumsum(q + 1) - 1] = True
        stream.append(u)
    hb = np.array(head, '<u2').tobytes()
    st = np.concatenate(stream) if stream else np.zeros(0, bool)
    return hb, st


def decode_bits(summary, sizes):
    nb = len(sizes)
    head = np.frombuffer(summary[:2 * nb], '<u2')
    total = sum(sizes)
    lb = int.from_bytes(summary[2 * nb:2 * nb + 2], 'little')
    st = np.unpackbits(np.frombuffer(summary[2 * nb + 2:2 * nb + 2 + lb], np.uint8), bitorder='little').astype(bool)
    out = np.zeros(total, bool)
    p = 0
    start = 0
    for N, h in zip(sizes, head.tolist()):
        n = h & 0x7FFF
        flip = h & 0x8000
        if n:
            k = rice_k(N, n)
            if k:
                r = st[p:p + n * k].reshape(n, k).astype(np.int64)
                r = (r << np.arange(k)).sum(1)
                p += n * k
            else:
                r = 0
            ones = np.flatnonzero(st[p:])[:n]
            q = np.diff(np.concatenate(([-1], ones))) - 1
            p += int(ones[-1]) + 1
            gaps = (q << k) + r
            pos = np.cumsum(gaps + 1) - 1
            seg = np.zeros(N, bool)
            seg[pos] = True
            if flip:
                seg = ~seg
            out[start:start + N] = seg
        elif flip:
            out[start:start + N] = True
        start += N
    return out, 2 * nb + 2 + lb


def build(text: bytes, shared: bytes) -> bytes:
    sh = parse(shared)
    d, s, dsorted, dorder = sh['d'], sh['s'], sh['dsorted'], sh['dorder']
    nd = len(d)
    bm = np.zeros(nd, bool)
    buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
    bloom_h = None
    for n in ALL_LENGTHS:
        h = hashes(buf, n)
        k = key32(h)
        if len(k) == 0:
            continue
        ind = np.zeros(len(k), bool)
        if nd:
            at = np.minimum(np.searchsorted(dsorted, k), nd - 1)
            ind = dsorted[at] == k
            bm[dorder[at[ind]]] = True
        if n == BLOOM_N:
            rest = ~ind
            if len(s):
                at2 = np.minimum(np.searchsorted(s, k), len(s) - 1)
                rest &= s[at2] != k
            bloom_h = h[rest]
    hb, st = encode_bits(bm, sh['sizes'], (sh['budget'] - 2 * len(sh['sizes']) - 2 - MINBLOOM) * 8)
    sb = np.packbits(st, bitorder='little').tobytes()
    pre = hb + len(sb).to_bytes(2, 'little') + sb
    mbytes = sh['budget'] - len(pre)
    m = mbytes * 8
    out = np.zeros(m, bool)
    if bloom_h is not None and len(bloom_h) and m > 0:
        pos = ((bloom_h * np.uint64(C1)) >> np.uint64(32)) % np.uint64(m)
        out[pos.astype(np.int64)] = True
    return pre + np.packbits(out, bitorder='little').tobytes()


def plan(query, sh):
    dmap, sset = sh['dmap'], sh['sset']
    dt, bt = set(), set()
    for n in ALL_LENGTHS:
        for i in range(len(query) - n + 1):
            h = py_hash(query[i:i + n], n)
            k = h >> 32
            j = dmap.get(k)
            if j is not None:
                dt.add(j)
            elif n == BLOOM_N and k not in sset:
                bt.add(((h * C1) & M64) >> 32)
    return tuple((t >> 3, 1 << (t & 7)) for t in dt), tuple(bt)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    sh = _SH.get(shared) or parse(shared)
    t = sh['plans'].get(query)
    if t is None:
        t = sh['plans'][query] = plan(query, sh)
    dec = sh['dec'].get(summary)
    if dec is None:
        bm, off = decode_bits(summary, sh['sizes'])
        bl = summary[off:]
        dec = sh['dec'][summary] = (np.packbits(bm, bitorder='little').tobytes(), bl, len(bl) * 8)
    bm, bl, m = dec
    for o, mk in t[0]:
        if not bm[o] & mk:
            return False
    if m:
        for h in t[1]:
            p = h % m
            if not (bl[p >> 3] >> (p & 7)) & 1:
                return False
    return True
