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
    tail={4: 2, 5: 1},         # level -> hash functions for grams unknown to train
    dmin=3,                    # sample partitions a gram needs to be "known"
    kq=6000,                   # simulated queries per cell
    pool=400_000,
    p_bm=0.30,                 # df share from which a gram gets an exact bit
    kmax=3,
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


def _encode(levels, known, tail):
    """levels: {n: (codes or byte rows, cls)}; known: {n: codes}."""
    head = {"levels": [], "known": [], "tail": {str(k): v for k, v in tail.items()}}
    blobs = []
    for n in sorted(levels):
        data, cls = levels[n]
        raw = _rows(data, n) if n <= 8 else np.ascontiguousarray(data.T).tobytes()
        head["levels"].append([n, len(cls)])
        blobs += [raw, cls.astype(np.uint8).tobytes()]
    for n in sorted(known):
        head["known"].append([n, len(known[n])])
        blobs.append(_rows(known[n], n))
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
        isbm = cls == 0
        bm = np.full(len(c), -1, dtype=np.int64)
        bm[isbm] = d.nb + np.arange(int(isbm.sum()))
        d.nb += int(isbm.sum())
        ids = (gid + np.arange(len(c))).astype(np.uint64) | (np.uint64(1) << np.uint64(60))
        gid += len(c)
        d.levels.append((n, c, cls, bm, ids))
    for n, cnt in head["known"]:
        d.known[n] = _unrows(body[at:at + n * cnt], n)
        at += n * cnt
    d.tail = {int(k): v for k, v in head["tail"].items()}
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
    lv = {n: i for i, (n, *_r) in enumerate(d.levels)}
    for n in sorted(set(lv) | set(d.tail)):
        c = codes(buf, n)
        if not len(c):
            continue
        c = np.unique(c)
        if n in lv:
            _, fc, cls, bm, ids = d.levels[lv[n]]
            if len(fc):
                idx = np.searchsorted(fc, c)
                idx[idx == len(fc)] = 0
                idx = idx[fc[idx] == c]
                k = cls[idx]
                bmpos.append(bm[idx[k == 0]])
                for j in range(3):
                    sel = idx[k > j]
                    if len(sel):
                        bloompos.append(_positions(ids[sel], j, m).astype(np.int64) + d.nb)
        if n in d.tail:
            kn = d.known[n]
            idx = np.searchsorted(kn, c)
            idx[idx == len(kn)] = 0
            u = c[kn[idx] != c] if len(kn) else c
            if n - 1 in d.tail and len(u):       # only grams whose shorter grams are all known
                u = _minimal(u, n, d.known[n - 1])
            if len(u):
                x = u ^ (np.uint64(n) << np.uint64(56))
                for j in range(d.tail[n]):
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


def _sample_queries(rng, big, so, L, vals, cnt, P, nS):
    pos = rng.integers(0, len(big) - L, P["pool"])
    pi = np.searchsorted(so, pos, side="right") - 1
    ok = (pos + L <= so[pi + 1]) & ((big[pos] & 0xC0) != 0x80)
    endc = big[np.minimum(pos + L, len(big) - 1)]
    ok &= (pos + L == so[pi + 1]) | ((endc & 0xC0) != 0x80)
    pos = pos[ok]
    mat = big[pos[:, None] + np.arange(L)]
    code = codes(mat, L)[:, 0]
    _, first = np.unique(code, return_index=True)
    first = rng.permutation(first)
    mat, code = mat[first], code[first]
    df = cnt[np.searchsorted(vals, code)]
    r1, r2 = int(0.01 * nS), int(0.2 * nS)
    cell = np.where(df <= r1, 1, np.where(df <= r2, 2, 3))
    K = P["kq"]
    keep = np.concatenate([np.flatnonzero(cell == c)[:K] for c in (1, 2, 3)])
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
    ac = codes(src, L)[:, 0]
    idx = np.searchsorted(vals, ac)
    idx[idx == len(vals)] = 0
    src = src[vals[idx] != ac][:K]
    qm = np.concatenate([src, mat[keep]])
    qc = np.concatenate([np.zeros(len(src), dtype=np.int64), cell[keep]])
    return qm, qc


def _train(texts, P, debug=None):
    rng = np.random.default_rng(12345)
    nS = len(texts)
    W = (nS + 63) // 64
    bufs = [np.frombuffer(t, dtype=np.uint8) for t in texts]
    big = np.concatenate(bufs)
    so = np.zeros(nS + 1, dtype=np.int64)
    so[1:] = np.cumsum([len(b) for b in bufs])
    dmin, tail = P["dmin"], P["tail"]
    Q = {}                      # L -> (matrix, cell)
    F = {}                      # n -> dict
    known, tailU = {}, {}
    for n in sorted(LEVELS, reverse=True):
        U = [np.unique(codes(b, n)) for b in bufs]
        if n in QLENS or n in tail:
            cat = np.concatenate(U)
            cat.sort()
            st = np.flatnonzero(np.concatenate(([True], cat[1:] != cat[:-1])))
            vals = cat[st]
            cnt = np.diff(np.concatenate((st, [len(cat)])))
            del cat
            if n in tail:
                known[n] = vals[cnt >= dmin]
                tailU[n] = U
            if n in QLENS:
                Q[n] = _sample_queries(rng, big, so, n, vals, cnt, P, nS)
            del vals, cnt
        cm = {L: codes(Q[L][0], n) for L in Q}
        C = np.unique(np.concatenate([x.ravel() for x in cm.values()]))
        slots = {L: np.searchsorted(C, cm[L]) for L in cm}
        pres = np.zeros((len(C), W * 64), dtype=bool)
        for i, u in enumerate(U):
            idx = np.searchsorted(C, u)
            idx[idx == len(C)] = 0
            pres[idx[C[idx] == u], i] = True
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
    # tail load: grams per partition that go to the Bloom filter unasked
    tail_load = 0.0
    for n in sorted(tail):
        tot = 0
        for u in tailU[n]:
            idx = np.searchsorted(known[n], u)
            idx[idx == len(known[n])] = 0
            x = u[known[n][idx] != u]
            if n - 1 in tail:
                x = _minimal(x, n, known[n - 1])
            tot += len(x)
        tail_load += tail[n] * tot / nS
    del tailU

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
    ncell = np.bincount(cells, minlength=12).astype(np.float64)
    wq = 1.0 / (12.0 * ncell[cells] * np.maximum(sk, 1.0))
    foff, off = {}, 0
    for n in LEVELS:
        foff[n] = off
        off += len(F[n]["C"])
    NF = off
    A = np.concatenate([~F[n]["bits"] & valid for n in LEVELS])
    df = nS - np.bitwise_count(A).sum(1)
    p = df / nS
    flevel = np.concatenate([np.full(len(F[n]["C"]), n) for n in LEVELS])
    # feature kinds: 0 none, 1 bitmap candidate, 2 bloom candidate, 3 tail
    kind = np.where(df >= dmin, np.where(p >= P["p_bm"], 1, 2), 0)
    kind[p > 0.985] = 0
    for n in tail:
        C = F[n]["C"]
        unk = df[foff[n]:foff[n] + len(C)] < dmin
        if n - 1 in tail:
            unk &= _inset(C & np.uint64((1 << (8 * (n - 1))) - 1), known[n - 1]) & _inset(C >> np.uint64(8), known[n - 1])
        kind[foff[n]:foff[n] + len(C)][unk] = 3
    iq, iff = [], []
    for n in LEVELS:
        for L, s in F[n]["slots"].items():
            iq.append(np.repeat(qoff[L] + np.arange(s.shape[0]), s.shape[1]))
            iff.append(foff[n] + s.ravel())
    iq = np.concatenate(iq)
    iff = np.concatenate(iff)
    key = np.unique(iq.astype(np.int64) * NF + iff)
    iq, iff = key // NF, key % NF
    del key
    m = kind[iff] > 0
    iq, iff = iq[m], iff[m]
    # absolute discounting of how many simulated queries of a cell hold the gram
    key = iff * 12 + cells[iq]
    _, inv, c = np.unique(key, return_inverse=True, return_counts=True)
    wd = wq[iq] * ((c - P["disc"]) / c)[inv]
    del key, inv, c
    wordix = np.arange(W, dtype=np.uint64)

    def rmask(f, step):
        x = (f.astype(np.uint64) * np.uint64(8) + np.uint64(step))[:, None] * np.uint64(W) + wordix
        return _mix(_mix(x) + np.uint64(0x1234567))

    kf = np.zeros(NF, dtype=np.int64)       # hash functions so far; bitmap -> -1
    # tail grams are in whatever the greedy decides
    tl = np.array([tail.get(int(n), 0) for n in flevel])
    for step in range(max(tail.values(), default=0)):
        sel = (kind[iff] == 3) & (tl[iff] > step)
        if sel.any():
            mk = A[iff[sel]] & rmask(iff[sel], np.full(int(sel.sum()), step))
            np.bitwise_and.at(Ub, iq[sel], ~mk)
    m = kind[iff] != 3
    iq, iff, wd = iq[m], iff[m], wd[m]
    cb = 1.0 / math.log(2.0)
    budget = (BUDGET_BYTES - P["charge"]) * 8 - tail_load * cb / P["fill"]
    spent = 0.0
    isbm = kind == 1
    jit = 1.0 + 0.01 * rng.random(NF)
    tau = None
    done = np.zeros(NF, dtype=bool)
    log = []
    for rnd in range(400):
        live = ~done[iff] & Ub[iq].any(1)
        iq, iff, wd = iq[live], iff[live], wd[live]
        if not len(iq):
            break
        mk = A[iff]
        bl = ~isbm[iff]
        if bl.any():
            mk[bl] &= rmask(iff[bl], kf[iff[bl]])
        ginc = wd * np.bitwise_count(Ub[iq] & mk).sum(1)
        g = np.bincount(iff, weights=ginc, minlength=NF)
        cost = np.where(isbm, 1.0, p * cb / P["fill"]) + np.where(kf == 0, 0.0008 * flevel, 0.0)
        ratio = g / cost * jit
        if tau is None:
            tau = ratio.max()
        cand = ratio >= tau
        if not cand.any():
            if tau < 1e-12:
                break
            tau *= P["decay"]
            continue
        rinc = np.where(cand[iff], ratio[iff], 0.0)
        best = np.zeros(NQ)
        np.maximum.at(best, iq, rinc)
        gb = np.bincount(iff, weights=ginc * (rinc >= best[iq]), minlength=NF)
        acc = np.flatnonzero(cand & (gb >= 0.5 * g))
        acc = acc[np.argsort(-ratio[acc])]
        cs = np.cumsum(cost[acc])
        over = spent + cs > budget
        acc = acc[~over]
        if len(acc):
            spent += float(cost[acc].sum())
            a = np.zeros(NF, dtype=bool)
            a[acc] = True
            sel = a[iff]
            np.bitwise_and.at(Ub, iq[sel], ~mk[sel])
            kf[acc] = np.where(isbm[acc], -1, kf[acc] + 1)
            done[acc] = isbm[acc] | (kf[acc] >= P["kmax"])
        log.append((rnd, tau, len(acc), spent))
        if over.any():
            break
    levels = {}
    for n in LEVELS:
        k = kf[foff[n]:foff[n] + len(F[n]["C"])]
        sel = np.flatnonzero(k != 0)
        cls = np.where(k[sel] < 0, 0, k[sel])
        if n <= 8:
            data = F[n]["C"][sel]
        else:
            data = np.zeros((len(sel), n), dtype=np.uint8)
            pos = np.full(len(F[n]["C"]), -1, dtype=np.int64)
            pos[sel] = np.arange(len(sel))
            for L, (fi, qi, oi) in F[n]["ex"].items():
                t = pos[fi]
                mm = t >= 0
                data[t[mm]] = Q[L][0][qi[mm][:, None], oi[mm][:, None] + np.arange(n)]
        levels[n] = (data, cls)
    shared = _encode(levels, known, tail)
    if debug is not None:
        debug.update(log=log, spent=spent, budget=budget, tail_load=tail_load, kf=kf, flevel=flevel, p=p,
                     ncell=ncell, known={n: len(v) for n, v in known.items()})
    return shared
