import math

import numpy as np

BUDGET = 6_250
PARTS = 6926
STEP = 20
# exact-bit dictionary: n -> (df lo, df hi, K top entries by occurrences*(1-df))
DICT = {16: (0.2, 0.9, 8000), 6: (0.2, 0.9, 12000)}
# ribbon classes: (n, lo, hi) on sampled document count (out of SAMPLE_L); lo == 0 means "default"
SAMPLE_L = 347
CLASSES = [(4, 0, 7), (4, 7, 35), (4, 35, 139), (4, 139, 208), (4, 208, 348),
           (5, 139, 208), (5, 70, 139), (6, 70, 139), (6, 139, 208)]
SCHED = [[0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0],
         [1, 1, 1, 0, 0, 0, 0, 0, 0], [2, 1, 1, 0, 0, 0, 0, 0, 0], [2, 1, 1, 1, 0, 0, 0, 0, 0],
         [2, 1, 1, 1, 0, 1, 0, 0, 0], [2, 1, 1, 1, 0, 1, 0, 1, 0], [2, 2, 1, 1, 0, 1, 0, 1, 0],
         [2, 2, 1, 1, 0, 1, 1, 1, 0], [2, 2, 1, 1, 0, 1, 1, 1, 1], [3, 2, 1, 1, 0, 1, 1, 1, 1],
         [3, 2, 2, 1, 0, 1, 1, 1, 1], [3, 2, 2, 1, 0, 1, 1, 2, 1], [3, 3, 2, 1, 0, 1, 1, 2, 1],
         [3, 3, 2, 2, 0, 1, 1, 2, 1], [3, 3, 2, 2, 1, 1, 1, 2, 1], [3, 3, 2, 2, 1, 1, 1, 2, 2],
         [4, 3, 2, 2, 1, 1, 1, 2, 2], [4, 3, 3, 2, 1, 1, 1, 2, 2], [4, 3, 3, 2, 1, 1, 2, 2, 2]]
KMAX = 4
W = 128
LOAD = 1.02
NSEEDS = 8
HDR = 3

P64 = np.uint64(0x100000001B3)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
M64 = (1 << 64) - 1
WMASK = (1 << W) - 1


def mix(c):
    c = c ^ (c >> np.uint64(31))
    c = c * C1
    c = c ^ (c >> np.uint64(29))
    c = c * C2
    return c ^ (c >> np.uint64(32))


def hashes(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    c = np.full(w, n, dtype=np.uint64)
    for j in range(n):
        c = c * P64 + buf[j:j + w].astype(np.uint64)
    return mix(c)


def key24(h):
    return (h >> np.uint64(40)).astype(np.int64)


ALL_N = sorted(set(DICT) | {c[0] for c in CLASSES})


def train(partitions):
    acc = {n: [] for n in ALL_N}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, np.uint8)
        for n in ALL_N:
            u, o = np.unique(hashes(buf, n), return_counts=True)
            acc[n].append((u, np.minimum(o, 65535).astype(np.uint16)))
    scale = SAMPLE_L / cnt
    dict_arrays = {}
    class_arrays = [np.zeros(0, np.int64) for _ in CLASSES]
    for n in ALL_N:
        g = np.concatenate([a for a, _ in acc[n]])
        o = np.concatenate([b for _, b in acc[n]])
        acc[n] = None
        order = np.argsort(g, kind="stable")
        g = g[order]
        o = o[order]
        del order
        st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        c = np.diff(np.r_[st, len(g)])
        o = np.add.reduceat(o.astype(np.int64), st).astype(np.float64)
        g = g[st]
        f = c / cnt
        dmask = np.zeros(len(g), bool)
        if n in DICT:
            lo, hi, K = DICT[n]
            v = np.where((f >= lo) & (f < hi), o * (1 - f), -1.0)
            top = np.argsort(-v, kind="stable")[:K]
            top = top[v[top] > 0]
            dmask[top] = True
            dict_arrays[n] = np.unique(key24(g[dmask]))
        cs = np.rint(c * scale)
        for ci, (cn, lo, hi) in enumerate(CLASSES):
            if cn != n or lo == 0:
                continue
            sel = (cs >= lo) & (cs < hi) & ~dmask
            class_arrays[ci] = np.unique(key24(g[sel]))
    keys = []
    tags = []
    for n in sorted(dict_arrays):
        keys.append(dict_arrays[n]); tags.append(np.full(len(dict_arrays[n]), DTAG))
    for ci, arr in enumerate(class_arrays):
        keys.append(arr); tags.append(np.full(len(arr), ci))
    keys = np.concatenate(keys).astype(np.int64)
    tags = np.concatenate(tags).astype(np.int64)
    order = np.lexsort((tags == DTAG, keys))[::-1]  # per key, dict entries win
    keys = keys[order]; tags = tags[order]
    keys, first = np.unique(keys, return_index=True)
    tags = tags[first]
    counts = np.bincount(keys >> 8, minlength=1 << 16)
    wide = int(counts.max() > 255)
    out = [np.array([len(keys), wide], "<u4").tobytes(),
           counts.astype("<u2" if wide else "u1").tobytes(),
           (keys & 255).astype("u1").tobytes()]
    t = np.zeros((len(tags) + 1) // 2 * 2, np.int64); t[:len(tags)] = tags
    out.append((t[0::2] | (t[1::2] << 4)).astype("u1").tobytes())
    return b"".join(out)


_PARSED = {}


def parse(shared):
    p = _PARSED.get(shared)
    if p is not None:
        return p
    N, wide = (int(x) for x in np.frombuffer(shared, "<u4", 2))
    pos = 8
    nb = 1 << 16
    counts = np.frombuffer(shared, "<u2" if wide else "u1", nb, pos).astype(np.int64)
    pos += nb * (2 if wide else 1)
    low = np.frombuffer(shared, "u1", N, pos).astype(np.int64)
    pos += N
    tb = np.frombuffer(shared, "u1", (N + 1) // 2, pos).astype(np.int64)
    tags = np.empty(len(tb) * 2, np.int64); tags[0::2] = tb & 15; tags[1::2] = tb >> 4
    tags = tags[:N]
    keys = (np.repeat(np.arange(nb, dtype=np.int64), counts) << 8) | low
    isd = tags == DTAG
    drank = np.where(isd, np.cumsum(isd) - 1, -1)
    base = int(isd.sum())
    dbytes = (base + 7) // 8
    total = BUDGET - math.ceil(len(shared) / PARTS)
    m = (total - HDR - dbytes) * 8
    p = ((keys, tags, drank), None, base, dbytes, m, {})
    _PARSED[shared] = p
    return p


DTAG = 15
DEFAULT = {}
for _ci, (_n, _lo, _hi) in enumerate(CLASSES):
    if _lo == 0:
        DEFAULT[_n] = _ci


def classify(h, n, D, carr):
    """returns (dict bit index or -1 per gram, class index or -1 per gram)"""
    keys, tags, drank = D
    k = (h >> np.uint64(40)).astype(np.int64)
    at = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
    hit = keys[at] == k
    tg = np.where(hit, tags[at], -1)
    didx = np.where(hit, drank[at], -1)
    cls = np.where(tg == DTAG, -1, tg)
    if n in DEFAULT:
        cls[~hit] = DEFAULT[n]
    return didx, cls


def rows_of(h, j, seed, m):
    """ribbon rows for grams h (uint64 array), replica j: (start, coef(int list), res)"""
    x = mix(h + np.uint64((j + 1) * 0x9E3779B97F4A7C15 % (1 << 64)) + np.uint64(seed * 0x632BE59BD9B4E019 % (1 << 64)))
    y = mix(x ^ np.uint64(0xD6E8FEB86659FD93))
    z = mix(y + np.uint64(0x2545F4914F6CDD1D))
    start = (x % np.uint64(m - W + 1)).astype(np.int64)
    res = (mix(z ^ np.uint64(0x7FB5D329728EA185)) >> np.uint64(63)).astype(np.int64)
    return start, y, z, res


def coefs(y, z):
    return [((int(a) << 64) | int(b) | 1) & WMASK for a, b in zip(y.tolist(), z.tolist())]


def ribbon(starts, cs, rs, m):
    C = [0] * m
    R = [0] * m
    for s, c, r in zip(starts, cs, rs):
        i = s
        while True:
            ci = C[i]
            if ci == 0:
                C[i] = c
                R[i] = r
                break
            c ^= ci
            r ^= R[i]
            if c == 0:
                if r:
                    return None
                break
            j = (c & -c).bit_length() - 1
            c >>= j
            i += j
    B = bytearray((m + 7) // 8)
    win = 0
    mask = (1 << (W - 1)) - 1
    for i in range(m - 1, -1, -1):
        c = C[i]
        b = (R[i] ^ ((c >> 1) & win).bit_count()) & 1 if c else 0
        if b:
            B[i >> 3] |= 1 << (i & 7)
        win = ((win << 1) | b) & mask
    return bytes(B)


def build(text, shared):
    D, carr, nd, dbytes, m, _ = parse(shared)
    buf = np.frombuffer(text, np.uint8)
    dbits = np.zeros(dbytes * 8, bool)
    per_class = [[] for _ in CLASSES]
    for n in ALL_N:
        h = np.unique(hashes(buf, n))
        didx, cls = classify(h, n, D, carr)
        dbits[didx[didx >= 0]] = True
        for ci in range(len(CLASSES)):
            per_class[ci].append(h[cls == ci])
    per_class = [np.concatenate(x) for x in per_class]
    counts = np.array([len(x) for x in per_class])
    cap = int(m / LOAD)
    levels = [lv for lv in range(len(SCHED)) if int(np.dot(SCHED[lv], counts)) <= cap]
    lv = max(levels) if levels else 0
    t = None
    out = None
    while out is None:
        if lv == 0:
            out = (0, 0, 0, bytes((m + 7) // 8))
            break
        ks = SCHED[lv]
        cstar, k0 = -1, 0
        fr = None
        if lv + 1 < len(SCHED):
            cstar = int(np.flatnonzero(np.array(SCHED[lv + 1]) - np.array(ks))[0])
            k0 = ks[cstar]
            fr = (per_class[cstar] & np.uint64(255)).astype(np.int64)
            if t is None:
                room = cap - int(np.dot(ks, counts))
                fs = np.sort(fr)
                t = int(fs[room]) if room < len(fs) else 256
                t = min(t, 255)
        else:
            t = 0
        st_l, cs_l, r_l = [], [], []
        for ci, k in enumerate(ks):
            for j in range(k):
                s, y, z, r = rows_of(per_class[ci], j, 0, m)
                st_l.append(s); cs_l += coefs(y, z); r_l.append(r)
        if cstar >= 0 and t > 0:
            hx = per_class[cstar][fr < t]
            s, y, z, r = rows_of(hx, k0, 0, m)
            st_l.append(s); cs_l += coefs(y, z); r_l.append(r)
        starts = np.concatenate(st_l)
        res = np.concatenate(r_l)
        order = np.argsort(starts, kind="stable")
        cs_sorted = [cs_l[i] for i in order.tolist()]
        B = ribbon(starts[order].tolist(), cs_sorted, res[order].tolist(), m)
        if B is not None:
            out = (lv, 0, t, B)
            break
        if t > 8:
            t = t * 3 // 4
        else:
            lv -= 1
            t = None
    lv, seed, t, B = out
    return bytes([lv, seed, t]) + np.packbits(dbits, bitorder="little").tobytes() + B


def _query_info(query, seed, D, carr, m, dbytes):
    buf = np.frombuffer(query, np.uint8)
    dl = []
    cl = [[] for _ in CLASSES]
    off = HDR + dbytes
    for n in ALL_N:
        h = np.unique(hashes(buf, n))
        if not len(h):
            continue
        didx, cls = classify(h, n, D, carr)
        dl += (didx[didx >= 0] + 8 * HDR).tolist()
        for ci in range(len(CLASSES)):
            hc = h[cls == ci]
            if not len(hc):
                continue
            per = []
            for j in range(KMAX):
                s, y, z, r = rows_of(hc, j, seed, m)
                per.append([(off + (a >> 3), c << (a & 7), b) for a, c, b in zip(s.tolist(), coefs(y, z), r.tolist())])
            frs = (hc & np.uint64(255)).tolist()
            for g in range(len(hc)):
                cl[ci].append((frs[g], [per[j][g] for j in range(KMAX)]))
    return sorted(set(dl)), cl


def _level_rows(cl, lv):
    """rows always checked at this level, rarest classes and first replicas first, and the extra rows"""
    ks = SCHED[lv]
    base = []
    for j in range(KMAX):
        for ci in ORDER:
            if j < ks[ci]:
                base += [rows[j] for _, rows in cl[ci]]
    cstar = CSTAR[lv]
    extra = []
    if cstar >= 0:
        k = ks[cstar]
        extra = [(fr, rows[k]) for fr, rows in cl[cstar]]
    return base, extra


def may_contain(summary, query, shared):
    D, carr, nd, dbytes, m, qc = parse(shared)
    lv = summary[0]
    key = (query, lv)
    info = qc.get(key)
    if info is None:
        qi = qc.get(query)
        if qi is None:
            qi = qc[query] = _query_info(query, 0, D, carr, m, dbytes)
        base, extra = _level_rows(qi[1], lv) if lv else ([], [])
        info = qc[key] = (qi[0], base, extra)
    dl, base, extra = info
    for r in dl:
        if not (summary[r >> 3] >> (r & 7)) & 1:
            return False
    fb = int.from_bytes
    for a, c, r in base:
        if (fb(summary[a:a + 18], "little") & c).bit_count() & 1 != r:
            return False
    if extra:
        t = summary[2]
        for fr, (a, c, r) in extra:
            if fr < t and (fb(summary[a:a + 18], "little") & c).bit_count() & 1 != r:
                return False
    return True


# check rarest classes first so absent queries exit early
ORDER = sorted(range(len(CLASSES)), key=lambda ci: CLASSES[ci][1])
CSTAR = [int(np.flatnonzero(np.array(SCHED[lv + 1]) - np.array(SCHED[lv]))[0]) if lv + 1 < len(SCHED) else -1
         for lv in range(len(SCHED))]
