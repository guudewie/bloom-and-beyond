"""Workload-aware partition summary.

train() samples partitions, simulates the query workload (random substrings of
6/10/16 bytes bucketed by document frequency, plus mutated "absent" ones) and
greedily picks variable-length grams whose absence proves the most simulated
queries absent per summary bit.  Frequent picked grams get one exact bit each
(a bitmap); infrequent ones go into a Bloom filter with a per-gram number of
hash functions.  Grams never seen in training ("tail" grams) go into the same
Bloom filter.  build() and the query planner share one function, checks(), that
maps bytes to the bit positions of the grams inside them, so a partition that
contains a query has every bit the query asks for.
"""
import json
import lzma
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 20                      # train on every STEP-th partition
LEVELS = (3, 4, 5, 6, 7, 8, 10, 12, 16)
QLENS = (6, 10, 16)
PARAMS = dict(
    tail=(4, 5),               # levels whose every known gram is listed, so unknown ones can be told
    edges=(0.015, 0.025, 0.04, 0.07, 0.11, 0.18),
    dmin=3,                    # sample partitions a gram needs to be "known"
    kq=270000,                 # simulated queries per cell
    pool=10_800_000,
    gamma=0.5,
    theta=20,                  # occurrences from which a string is enumerated, not drawn
    heavy=0.7,
    kabs=60000,
    p_bm=0.20,                 # df share from which a gram gets an exact bit
    kmax=3,
    bshare=0.4,
    mindisc=0.05,
    disc=0.75,                 # absolute discount on query counts
    charge=160,                # guessed shared charge, bytes per partition
    decay=0.8,
    fill=1.0,                  # scale on the Bloom budget
)
M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xC2B2AE3D27D4EB4F)
HC = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
      np.uint64(0x165667B19E3779F9), np.uint64(0xD6E8FEB86659FD93))
SALT = np.uint64(0x5851F42D4C957F2D)


def codes(a: np.ndarray, n: int) -> np.ndarray:
    """Code of every n-gram along the last axis: exact for n <= 8, a hash above."""
    w = a.shape[-1] - n + 1
    if w <= 0:
        return np.zeros(a.shape[:-1] + (0,), dtype=np.uint64)
    if n <= 8:
        c = a[..., 0:w].astype(np.uint64)
        for j in range(1, n):
            c |= a[..., j:j + w].astype(np.uint64) << np.uint64(8 * j)
        return c
    return (codes(a, 8)[..., :w] * M1 + codes(a[..., 8:], n - 8)) * M2


def _mix(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _positions(x: np.ndarray, j: int, m: int) -> np.ndarray:
    return ((_mix(x ^ SALT) * HC[j]) >> np.uint64(20)) % np.uint64(m)


# ---------------------------------------------------------------- shared codec

def _rows(c: np.ndarray, n: int) -> bytes:
    """Sorted codes of an exact level as column-planar big-endian rows."""
    b = np.zeros((len(c), n), dtype=np.uint8)
    for j in range(n):
        b[:, j] = (c >> np.uint64(8 * j)) & np.uint64(255)
    return np.ascontiguousarray(b.T).tobytes()


def _unrows(raw: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n, -1)
    c = np.zeros(b.shape[1], dtype=np.uint64)
    for j in range(n):
        c |= b[j].astype(np.uint64) << np.uint64(8 * j)
    return c


def _encode(levels, tailk):
    """levels: {n: (codes or byte rows, cls)}; cls 1-3 hash functions, 255 exact bit, 0 known only."""
    head = {"levels": [], "tail": {str(k): v for k, v in tailk.items()}}
    blobs = []
    for n in sorted(levels):
        data, cls = levels[n]
        raw = _rows(data, n) if n <= 8 else np.ascontiguousarray(data.T).tobytes()
        head["levels"].append([n, len(cls)])
        blobs += [raw, cls.astype(np.uint8).tobytes()]
    h = json.dumps(head).encode()
    body = len(h).to_bytes(4, "little") + h + b"".join(blobs)
    return lzma.compress(body, preset=9 | lzma.PRESET_EXTREME)


class _Dict:
    pass


_CACHE = {}
_LAST = [None, None]


def _load(shared: bytes):
    if _LAST[0] is shared:
        return _LAST[1]
    d = _CACHE.get(shared)
    if d is None:
        d = _parse(shared)
        _CACHE[shared] = d
    _LAST[0], _LAST[1] = shared, d
    return d


def _parse(shared: bytes):
    d = _Dict()
    d.bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    d.levels = []
    d.known = {}
    d.tail = {}
    d.plans = {}
    d.nb = 0
    if not shared:
        d.m = d.bits
        return d
    body = lzma.decompress(shared)
    hl = int.from_bytes(body[:4], "little")
    head = json.loads(body[4:4 + hl])
    at = 4 + hl
    gid = 0
    for n, cnt in head["levels"]:
        raw = body[at:at + n * cnt]
        at += n * cnt
        cls = np.frombuffer(body[at:at + cnt], dtype=np.uint8)
        at += cnt
        if n <= 8:
            c = _unrows(raw, n)
        else:
            c = codes(np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8).reshape(n, cnt).T), n)[:, 0]
        order = np.argsort(c, kind="stable")
        c, cls = c[order], cls[order]
        keep = np.concatenate(([True], c[1:] != c[:-1])) if cnt else np.zeros(0, bool)
        c, cls = c[keep], cls[keep]
        isbm = cls == 255
        bm = np.full(len(c), -1, dtype=np.int64)
        bm[isbm] = d.nb + np.arange(int(isbm.sum()))
        d.nb += int(isbm.sum())
        ids = (gid + np.arange(len(c))).astype(np.uint64) | (np.uint64(1) << np.uint64(60))
        gid += len(c)
        d.levels.append((n, c, cls, bm, ids))
    d.tail = {int(k): v for k, v in head["tail"].items()}
    d.lv = {e[0]: i for i, e in enumerate(d.levels)}
    d.m = d.bits - d.nb
    return d


def _inset(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    if not len(table):
        return np.zeros(len(x), dtype=bool)
    idx = np.searchsorted(table, x)
    idx[idx == len(table)] = 0
    return table[idx] == x


def _minimal(u: np.ndarray, n: int, k1: np.ndarray) -> np.ndarray:
    """The n-grams of u whose two (n-1)-grams are both known."""
    return u[_inset(u & np.uint64((1 << (8 * (n - 1))) - 1), k1) & _inset(u >> np.uint64(8), k1)]


def checks(buf: np.ndarray, d) -> list:
    """Bit positions asked of a summary by the grams of buf, most telling first."""
    tailpos, bloompos, bmpos = [], [], []
    m = d.m
    for n, fc, cls, bm, ids in d.levels:
        c = codes(buf, n)
        if not len(c):
            continue
        c = _uniq(c)
        idx = np.searchsorted(fc, c)
        idx[idx == len(fc)] = 0
        hit = fc[idx] == c if len(fc) else np.zeros(len(c), dtype=bool)
        idx = idx[hit]
        k = cls[idx]
        bmpos.append(bm[idx[k == 255]])
        for j in range(3):
            sel = idx[(k > j) & (k < 255)]
            if len(sel):
                bloompos.append(_positions(ids[sel], j, m).astype(np.int64) + d.nb)
        kt = d.tail.get(n, 0)
        if kt:
            u = c[~hit]
            if n - 1 in d.tail and len(u):       # only grams whose shorter grams are all known
                u = _minimal(u, n, d.levels[d.lv[n - 1]][1])
            if len(u):
                x = u ^ (np.uint64(n) << np.uint64(56))
                for j in range(kt):
                    tailpos.append(_positions(x, j, m).astype(np.int64) + d.nb)
    return tailpos + bloompos + bmpos


def build(text: bytes, shared: bytes = b"") -> bytes:
    d = _load(shared)
    bits = np.zeros(d.bits, dtype=bool)
    for p in checks(np.frombuffer(text, dtype=np.uint8), d):
        bits[p] = True
    return np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    d = _LAST[1] if _LAST[0] is shared else _load(shared)
    plan = d.plans.get(query)
    if plan is None:
        ps = checks(np.frombuffer(query, dtype=np.uint8), d)
        seen = dict.fromkeys(int(x) for p in ps for x in p)
        plan = d.plans[query] = tuple((p >> 3, 1 << (p & 7)) for p in seen)
    for i, mask in plan:
        if not summary[i] & mask:
            return False
    return True


# ---------------------------------------------------------------------- train

def train(partitions) -> bytes:
    texts = [t for i, t in enumerate(partitions) if i % STEP == 0]
    return _train(texts, PARAMS)


def _sample_queries(rng, big, so, L, vals, cnt, occ, P, nS):
    """Simulated queries of one length: matrix, cell (0 absent, 1 rare, 2 medium, 3 common),
    weight within the cell, and whether the weight is exact ("heavy") or the query was drawn."""
    pos = rng.integers(0, len(big) - L, P["pool"])
    pi = np.searchsorted(so, pos, side="right") - 1
    ok = (pos + L <= so[pi + 1]) & ((big[pos] & 0xC0) != 0x80)
    endc = big[np.minimum(pos + L, len(big) - 1)]
    ok &= (pos + L == so[pi + 1]) | ((endc & 0xC0) != 0x80)
    pos = pos[ok]
    mat = big[pos[:, None] + np.arange(L)]
    code = codes(mat, L)[:, 0]
    at = np.searchsorted(vals, code)
    r1, r2 = int(0.01 * nS), int(0.2 * nS)
    # a string is asked with weight occ^(1-gamma) * df^gamma: between drawing a position
    # and drawing one of a partition's distinct strings
    wv = occ.astype(np.float64) ** (1.0 - P["gamma"]) * cnt.astype(np.float64) ** P["gamma"]
    vcell = np.where(cnt <= r1, 1, np.where(cnt <= r2, 2, 3))
    cell = vcell[at]
    acc = rng.random(len(at)) < (cnt[at] / occ[at]) ** P["gamma"]
    uat, ufirst = np.unique(at, return_index=True)
    K = P["kq"]
    mats, cells, ws, heavy = [], [], [], []
    for c in (1, 2, 3):
        mass = wv[vcell == c].sum()
        cu = uat[vcell[uat] == c]
        cf = ufirst[vcell[uat] == c]
        theta = P["theta"]
        o = occ[cu]
        cap = int(K * P["heavy"])
        if (o >= theta).sum() > cap:
            theta = np.sort(o)[-cap]
        hm = o >= theta
        hmass_all = wv[(vcell == c) & (occ >= theta)].sum()
        hw = wv[cu[hm]]
        nl = K - int(hm.sum())
        li = np.flatnonzero(acc & (cell == c) & (occ[at] < theta))[:nl]
        if hm.any():
            mats.append(mat[cf[hm]])
            cells.append(np.full(int(hm.sum()), c))
            ws.append(hw / hw.sum() * (hmass_all / mass))
            heavy.append(np.ones(int(hm.sum()), dtype=bool))
        mats.append(mat[li])
        cells.append(np.full(len(li), c))
        ws.append(np.full(len(li), (1.0 - hmass_all / mass) / max(len(li), 1)))
        heavy.append(np.zeros(len(li), dtype=bool))
    # absent: mutate one byte, or splice two windows
    src = big[pos[rng.integers(0, len(pos), 3 * K)][:, None] + np.arange(L)].copy()
    oth = big[pos[rng.integers(0, len(pos), 3 * K)][:, None] + np.arange(L)]
    j = rng.integers(0, L, len(src))
    r = np.arange(len(src))
    half = r % 2 == 0
    good = np.ones(len(src), dtype=bool)
    mut = half & (src[r, j] < 128)
    good &= ~half | mut
    src[r[mut], j[mut]] = rng.integers(97, 123, int(mut.sum()))
    j2 = rng.integers(2, L - 1, len(src))
    sp = ~half & (src[r, j2 - 1] < 128) & (oth[r, j2] < 128)
    good &= half | sp
    tailmask = np.arange(L)[None, :] >= j2[:, None]
    src = np.where(sp[:, None] & tailmask, oth, src)
    src = src[good]
    src = src[~_inset(codes(src, L)[:, 0], vals)][:P["kabs"]]
    mats.append(src)
    cells.append(np.zeros(len(src), dtype=np.int64))
    ws.append(np.full(len(src), 1.0 / len(src)))
    heavy.append(np.zeros(len(src), dtype=bool))
    return np.concatenate(mats), np.concatenate(cells), np.concatenate(ws), np.concatenate(heavy)


def _clear(Ub, iq, M, iff, sel, dq):
    """Ub[q] &= ~M[f] for the selected incidences (iq is sorted); marks the queries stale."""
    if not len(sel):
        return
    q = iq[sel]
    st = np.flatnonzero(np.concatenate(([True], q[1:] != q[:-1])))
    Ub[q[st]] &= ~np.bitwise_or.reduceat(M[iff[sel]], st, axis=0)
    dq[q[st]] = True


def _uniq(c):
    c = np.sort(c.ravel())
    if len(c) < 2:
        return c
    keep = np.empty(len(c), dtype=bool)
    keep[0] = True
    np.not_equal(c[1:], c[:-1], out=keep[1:])
    return c[keep]


def _train(texts, P, debug=None):
    rng = np.random.default_rng(12345)
    nS = len(texts)
    W = (nS + 63) // 64
    bufs = [np.frombuffer(t, dtype=np.uint8) for t in texts]
    big = np.concatenate(bufs)
    so = np.zeros(nS + 1, dtype=np.int64)
    so[1:] = np.cumsum([len(b) for b in bufs])
    dmin, tail = P["dmin"], tuple(P["tail"])
    edges = np.array(P["edges"])
    NBIN = len(edges) + 2           # 0 unknown, 1.. known by df share
    cb = 1.0 / math.log(2.0) / P["fill"]
    Q, F = {}, {}
    known, kdf, tailU = {}, {}, {}
    import time as _t; _t0=_t.time()
    for n in sorted(LEVELS, reverse=True):
        print('L',n,round(_t.time()-_t0,1),flush=True)
        occ = None
        if n in QLENS:
            UC = [np.unique(codes(b, n), return_counts=True) for b in bufs]
            U = [u for u, _ in UC]
        else:
            U = [_uniq(codes(b, n)) for b in bufs]
        if n in QLENS or n in tail:
            cat = np.concatenate(U)
            if n in QLENS:
                order = np.argsort(cat, kind="stable")
                cat = cat[order]
                oc = np.concatenate([c for _, c in UC])[order]
                del UC, order
            else:
                cat.sort()
            st = np.flatnonzero(np.concatenate(([True], cat[1:] != cat[:-1])))
            vals = cat[st]
            cnt = np.diff(np.concatenate((st, [len(cat)])))
            if n in QLENS:
                occ = np.add.reduceat(oc, st)
                del oc
            del cat
            if n in tail:
                known[n] = vals[cnt >= dmin]
                kdf[n] = cnt[cnt >= dmin]
                tailU[n] = U
            if n in QLENS:
                Q[n] = _sample_queries(rng, big, so, n, vals, cnt, occ, P, nS)
            del vals, cnt
        print(' q',round(_t.time()-_t0,1),flush=True)
        cm = {L: codes(Q[L][0], n) for L in Q}
        C = np.unique(np.concatenate([x.ravel() for x in cm.values()]))
        slots = {L: np.searchsorted(C, cm[L]) for L in cm}
        print(' c',round(_t.time()-_t0,1),len(C),flush=True)
        pres = np.zeros((len(C), W * 64), dtype=bool)
        for i, u in enumerate(U):
            idx = np.searchsorted(C, u)
            idx[idx == len(C)] = 0
            pres[idx[C[idx] == u], i] = True
        print(' p',round(_t.time()-_t0,1),flush=True)
        bits = np.packbits(pres, axis=1, bitorder="little").view(np.uint64)
        del pres
        ex = {}
        if n > 8:               # keep bytes of an example of every candidate
            for L in cm:
                flat = slots[L].ravel()
                _, fi = np.unique(flat, return_index=True)
                ex[L] = (flat[fi], fi // slots[L].shape[1], fi % slots[L].shape[1])
        F[n] = dict(C=C, bits=bits, slots=slots, ex=ex)
        del U
    # classes: (tail level, df bin); their cost is the Bloom load of every gram in the class
    ccost = np.zeros(len(tail) * NBIN)
    kbin = {}
    for ti, n in enumerate(tail):
        tot = 0
        for u in tailU[n]:
            x = u[~_inset(u, known[n])]
            if n - 1 in tail:
                x = _minimal(x, n, known[n - 1])
            tot += len(x)
        ccost[ti * NBIN] = tot / nS * cb
        kbin[n] = 1 + np.searchsorted(edges, kdf[n] / nS)
        ccost[ti * NBIN:(ti + 1) * NBIN] += np.bincount(kbin[n], weights=kdf[n] / nS * cb, minlength=NBIN)
        ccost[ti * NBIN + NBIN - 1] = 1e30          # df share >= p_bm: exact-bit candidates
    del tailU

    print('asm',round(_t.time()-_t0,1),flush=True)
    # ---- assemble the greedy problem
    qoff, off = {}, 0
    cells, Tb = [], []
    for li, L in enumerate(QLENS):
        qoff[L] = off
        off += len(Q[L][1])
        cells.append(li * 4 + Q[L][1])
        Tb.append(F[L]["bits"][F[L]["slots"][L][:, 0]])
    NQ = off
    cells = np.concatenate(cells)
    Tb = np.concatenate(Tb)
    valid = np.zeros(W * 64, dtype=bool)
    valid[:nS] = True
    valid = np.packbits(valid, bitorder="little").view(np.uint64)
    Ub = ~Tb & valid
    sk = np.bitwise_count(Ub).sum(1).astype(np.float64)
    # drawn queries: part A nominates single grams, part B judges whole classes honestly;
    # exactly weighted queries do both
    qw = np.concatenate([Q[L][2] for L in QLENS])
    qheavy = np.concatenate([Q[L][3] for L in QLENS])
    roleB = rng.random(NQ) < P["bshare"]
    inA = qheavy | ~roleB
    inB = qheavy | roleB
    wA = np.zeros(NQ)
    wB = np.zeros(NQ)
    for c in range(12):
        m = cells == c
        lm = m & ~qheavy
        lmass = qw[lm].sum()
        for w_, in_ in ((wA, inA), (wB, inB)):
            w_[m & qheavy] = qw[m & qheavy]
            sel = lm & in_
            w_[sel] = lmass / max(int(sel.sum()), 1)
    base = 1.0 / (12.0 * np.maximum(sk, 1.0))
    wA *= base
    wB *= base
    ncell = np.bincount(cells, minlength=12)
    foff, off = {}, 0
    for n in LEVELS:
        foff[n] = off
        off += len(F[n]["C"])
    NF = off
    print('  a',round(_t.time()-_t0,1),flush=True)
    A = np.concatenate([~F[n]["bits"] & valid for n in LEVELS])
    df = nS - np.bitwise_count(A).sum(1)
    p = df / nS
    flevel = np.concatenate([np.full(len(F[n]["C"]), n) for n in LEVELS])
    flidx = np.concatenate([np.full(len(F[n]["C"]), i) for i, n in enumerate(LEVELS)])
    # kinds: 0 none, 1 exact-bit candidate, 2 Bloom candidate, 3 unknown gram of a tail level
    kind = np.where(df >= dmin, np.where(p >= P["p_bm"], 1, 2), 0)
    kind[p > 0.985] = 0
    fcls = np.full(NF, -1, dtype=np.int64)
    for ti, n in enumerate(tail):
        C = F[n]["C"]
        sl = slice(foff[n], foff[n] + len(C))
        unk = df[sl] < dmin
        if n - 1 in tail:
            unk &= _inset(C & np.uint64((1 << (8 * (n - 1))) - 1), known[n - 1]) & _inset(C >> np.uint64(8), known[n - 1])
        kind[sl][unk] = 3
        b = np.where(unk, 0, 1 + np.searchsorted(edges, p[sl]))
        fcls[sl] = np.where((kind[sl] == 2) | (kind[sl] == 3), ti * NBIN + b, -1)
    print('  a',round(_t.time()-_t0,1),flush=True)
    iq, iff = [], []
    for n in LEVELS:
        for L, s in F[n]["slots"].items():
            iq.append(np.repeat(qoff[L] + np.arange(s.shape[0]), s.shape[1]))
            iff.append(foff[n] + s.ravel())
    iq = np.concatenate(iq)
    iff = np.concatenate(iff)
    key = _uniq(iq.astype(np.int64) * NF + iff)
    print('  a',round(_t.time()-_t0,1),flush=True)
    iq, iff = key // NF, key % NF
    del key
    m = kind[iff] > 0
    iq, iff = iq[m], iff[m]
    # Good-Turing discount of how many simulated queries of a cell hold the gram
    print('  a',round(_t.time()-_t0,1),flush=True)
    lightA = (inA & ~qheavy)[iq]
    key = (iff * 12 + cells[iq])[lightA]
    uk, c = np.unique(key, return_counts=True)
    inv = np.minimum(np.searchsorted(uk, iff * 12 + cells[iq]), len(uk) - 1)
    print('  a',round(_t.time()-_t0,1),flush=True)
    stratum = flidx[uk // 12] * 12 + uk % 12
    R = 6
    nr = np.zeros((len(LEVELS) * 12, R + 2))
    np.add.at(nr, (stratum, np.minimum(c, R + 1)), 1.0)
    r = np.arange(1, R + 1)
    gt = (r + 1) * nr[:, 2:R + 2] / np.maximum(nr[:, 1:R + 1], 1.0) / r
    gt[:, R - 1] = (R - 0.75) / R
    gt = np.where(nr[:, 1:R + 1] >= 30, np.clip(gt, 0.0, 1.0), (r - P["disc"]) / r)
    mult = np.where(c <= R, gt[stratum, np.minimum(c, R) - 1], (c - P["disc"]) / c)
    disc = np.where(lightA, mult[inv], 1.0)
    gA = wA[iq] * disc                      # per incidence: weight as evidence for the single gram
    gB = wB[iq]                             # ... and for its class
    del key, inv, c, uk
    # grams that no class holds and whose single-gram evidence is negligible cannot be picked
    print('  a',round(_t.time()-_t0,1),flush=True)
    best = np.zeros(NF)
    np.maximum.at(best, iff, np.where(inA[iq], disc, 0.0))
    m = ((fcls >= 0) | (best >= P["mindisc"]))[iff]
    iq, iff, gA, gB = iq[m], iff[m], gA[m], gB[m]
    del disc
    del best, m
    if debug is not None:
        import time
        debug["t_greedy0"] = time.time()
        debug["ninc"] = len(iq)
    print('greedy',round(_t.time()-_t0,1),len(iq),flush=True)
    wordix = np.arange(W, dtype=np.uint64)

    def rmask(f, step):
        x = (f.astype(np.uint64) * np.uint64(8) + step.astype(np.uint64))[:, None] * np.uint64(W) + wordix
        return _mix(_mix(x) + np.uint64(0x1234567))

    kt = np.zeros(NF, dtype=np.int64)       # hash functions so far
    bmsel = np.zeros(NF, dtype=bool)
    kclass = np.zeros(len(ccost), dtype=np.int64)
    budget = (BUDGET_BYTES - P["charge"]) * 8
    spent = 0.0
    isbm = kind == 1
    indiv = kind != 3
    jit = 1.0 + 0.01 * rng.random(NF)
    tau = None
    done = np.zeros(NF, dtype=bool)
    log = []
    kmax = P["kmax"]
    full = False
    M = A.copy()                            # per gram: partitions its next step would rule out
    blf = np.flatnonzero(~isbm)
    M[blf] &= rmask(blf, kt[blf])
    raw = np.zeros(len(iq))
    dq = np.ones(NQ, dtype=bool)            # queries / grams whose gains are stale
    dfe = np.ones(NF, dtype=bool)
    for rnd in range(500):
        if rnd % 6 == 5:
            live = ~done[iff] & Ub[iq].any(1)
            iq, iff, gA, gB, raw = iq[live], iff[live], gA[live], gB[live], raw[live]
        if not len(iq):
            break
        ix = np.flatnonzero(dq[iq] | dfe[iff])
        for a0 in range(0, len(ix), 1 << 18):
            j = ix[a0:a0 + (1 << 18)]
            fj = iff[j]
            raw[j] = np.bitwise_count(Ub[iq[j]] & M[fj]).sum(1) * ~done[fj]
        dq[:] = False
        dfe[:] = False
        ginc = raw * gA
        g = np.bincount(iff, weights=ginc, minlength=NF) * indiv
        cost = np.where(isbm, 1.0, np.maximum(p, 0.5 / nS) * cb) + np.where((kt == 0) & (fcls < 0), 0.0008 * flevel, 0.0)
        ratio = g / cost * jit
        ic = fcls[iff]
        hc = ic >= 0
        gc = np.bincount(ic[hc], weights=(raw * gB)[hc], minlength=len(ccost))
        cratio = np.where(kclass < kmax, gc / np.maximum(ccost, 1e-9), 0.0)
        if tau is None:
            tau = max(ratio.max(), cratio.max())
        bc = int(np.argmax(cratio))
        if cratio[bc] >= tau and spent + ccost[bc] <= budget:
            sel = np.flatnonzero((ic == bc) & (raw > 0))
            _clear(Ub, iq, M, iff, sel, dq)
            members = np.flatnonzero(fcls == bc)
            kt[members] += 1
            kclass[bc] += 1
            done[members] = kt[members] >= kmax
            dfe[members] = True
            M[members] = A[members] & rmask(members, kt[members])
            spent += float(ccost[bc])
            log.append((rnd, tau, -1 - bc, spent))
            continue
        cand = ratio >= tau
        if not cand.any():
            if tau < 1e-13 or full:
                break
            tau *= P["decay"]
            continue
        rinc = np.where(cand[iff], ratio[iff], 0.0)
        st = np.flatnonzero(np.concatenate(([True], iq[1:] != iq[:-1])))
        best = np.repeat(np.maximum.reduceat(rinc, st), np.diff(np.concatenate((st, [len(iq)]))))
        gb = np.bincount(iff, weights=ginc * (rinc >= best), minlength=NF)
        acc = np.flatnonzero(cand & (gb >= 0.5 * g))
        acc = acc[np.argsort(-ratio[acc])]
        over = spent + np.cumsum(cost[acc]) > budget
        acc = acc[~over]
        if len(acc):
            spent += float(cost[acc].sum())
            a = np.zeros(NF, dtype=bool)
            a[acc] = True
            _clear(Ub, iq, M, iff, np.flatnonzero(a[iff] & (raw > 0)), dq)
            bmsel[acc] = isbm[acc]
            kt[acc] += ~isbm[acc]
            done[acc] = isbm[acc] | (kt[acc] >= kmax)
            dfe[acc] = True
            bl = acc[~isbm[acc]]
            M[bl] = A[bl] & rmask(bl, kt[bl])
        log.append((rnd, tau, len(acc), spent))
        if over.any():
            full = True
            break
    print('end',round(_t.time()-_t0,1),flush=True)
    est = np.bincount(cells, weights=wB * np.bitwise_count(Ub).sum(1), minlength=12)
    est = 1.0 - 12.0 * est
    levels, tailk = {}, {}
    for n in LEVELS:
        C = F[n]["C"]
        k = np.where(bmsel[foff[n]:foff[n] + len(C)], 255, kt[foff[n]:foff[n] + len(C)])
        if n in tail:
            ti = tail.index(n)
            tailk[n] = int(kclass[ti * NBIN])
            cls = kclass[ti * NBIN + kbin[n]]
            at = np.searchsorted(known[n], C)
            at[at == len(known[n])] = 0
            hit = (known[n][at] == C) & (kind[foff[n]:foff[n] + len(C)] != 3)
            cls[at[hit]] = k[hit]
            levels[n] = (known[n], cls)
            continue
        k = np.where(kind[foff[n]:foff[n] + len(C)] == 3, 0, k)
        sel = np.flatnonzero(k != 0)
        if n <= 8:
            data = C[sel]
        else:
            data = np.zeros((len(sel), n), dtype=np.uint8)
            pos = np.full(len(C), -1, dtype=np.int64)
            pos[sel] = np.arange(len(sel))
            for L, (fi, qi, oi) in F[n]["ex"].items():
                t = pos[fi]
                mm = t >= 0
                data[t[mm]] = Q[L][0][qi[mm][:, None], oi[mm][:, None] + np.arange(n)]
        levels[n] = (data, k[sel])
    shared = _encode(levels, tailk)
    if debug is not None:
        debug.update(log=log, spent=spent, budget=budget, kf=np.where(bmsel, -1, kt), flevel=flevel, p=p,
                     ncell=ncell, est=est, kclass=kclass.reshape(len(tail), NBIN), ccost=ccost.reshape(len(tail), NBIN), gt=gt, tailk=tailk)
    return shared
