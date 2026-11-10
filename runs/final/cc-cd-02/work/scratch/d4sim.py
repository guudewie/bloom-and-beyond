import math
import numpy as np

PARTITIONS = 9423
BUDGET = 6250
HI = 0.995               # 4-grams at least this common are ignored
LO4 = 0.25               # 4-grams at least this common get an exact bit
BLOOM_BITS = 22000
REAL = 22000
OVER = 1.08
MENU = tuple(range(4000, 64000, 500))
_OLDMENU = (8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 24000, 26000, 28000, 30000, 33000, 36000)
ALPHA = 1.6
KMAX = 1
LEVELS = ((6, 0.15, 1.0),)  # (n, df_lo, df_hi): conditional exact bits for these grams
SAMPLE = 4
PRIORITY = 'df'
M1 = 0x9E3779B97F4A7C15
M2 = 0xC2B2AE3D27D4EB4F
MASK = (1 << 64) - 1
U = np.uint64


def _codes(arr, n):
    w = len(arr) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    c = np.zeros(w, np.uint64)
    a = arr.astype(np.uint64)
    for j in range(n):
        c |= a[j:j + w] << U(8 * j)
    return c


def _lens():
    return sorted({4} | {n for n, _, _ in LEVELS})


def train(partitions) -> bytes:
    LSx = _lens()
    acc = {n: None for n in LSx}
    buf = {n: [] for n in LSx}
    total = 0

    def flush():
        for n in LSx:
            if not buf[n]:
                continue
            u, c = np.unique(np.concatenate(buf[n]), return_counts=True)
            c = c.astype(np.int32)
            if acc[n] is not None:
                u = np.concatenate([acc[n][0], u]); c = np.concatenate([acc[n][1], c])
                o = np.argsort(u, kind='stable'); u = u[o]; c = c[o]
                first = np.r_[True, u[1:] != u[:-1]]
                c = np.bincount(np.cumsum(first) - 1, weights=c).astype(np.int32); u = u[first]
                keep = c >= 2
                u = u[keep]; c = c[keep]
            acc[n] = (u, c); buf[n] = []

    for i, text in enumerate(partitions):
        if i % SAMPLE:
            continue
        arr = np.frombuffer(text, np.uint8)
        for n in LSx:
            buf[n].append(np.unique(_codes(arr, n)))
        total += 1
        if total % 100 == 0:
            flush()
    flush()
    return make_shared({n: (acc[n][0], acc[n][1] / total) for n in LSx})


def make_shared(stats):
    u, f = stats[4]
    d4 = np.sort(u[(f >= LO4) & (f < HI)]).astype('<u4')
    stop = np.sort(u[(f >= HI)]).astype('<u4')
    parts = [np.array([len(d4), len(stop), len(LEVELS)], '<u4').tobytes(), d4.tobytes(), stop.tobytes()]
    u4, f4 = stats[4]
    for n, lo, hi in LEVELS:
        u, f = stats[n]
        m = (f >= lo) & (f < hi)
        u = u[m]; f = f[m]
        if PRIORITY == 'df':
            key = -f
        else:
            minsub = np.ones(len(u))
            for i in range(n - 3):
                sub = (u >> U(8 * i)) & U(0xFFFFFFFF)
                at = np.minimum(np.searchsorted(u4, sub), len(u4) - 1)
                fs = np.where(u4[at] == sub, f4[at], 0.0)
                minsub = np.minimum(minsub, fs)
            minsub = np.maximum(minsub, f)
            if PRIORITY == 'gain':
                key = -(1 - f / minsub)
            elif PRIORITY == 'gainw':
                key = -(minsub - f)
            else:
                key = -(1 - f / minsub) * f ** PRIORITY
        g = u[np.argsort(key, kind='stable')].astype('<u8')
        parts.append(np.array([n, len(g)], '<u4').tobytes())
        parts.append(g.tobytes())
    return b''.join(parts)


_PARSED = {}


def _parse(shared):
    p = _PARSED.get(shared)
    if p is not None:
        return p
    _PARSED.clear()
    nd4, nstop, nlev = np.frombuffer(shared[:12], '<u4').tolist()
    off = 12
    d4 = np.frombuffer(shared[off:off + 4 * nd4], '<u4'); off += 4 * nd4
    stop = np.frombuffer(shared[off:off + 4 * nstop], '<u4'); off += 4 * nstop
    levels = []
    for _ in range(nlev):
        n, g = np.frombuffer(shared[off:off + 8], '<u4').tolist(); off += 8
        grams = np.frombuffer(shared[off:off + 8 * g], '<u8'); off += 8 * g
        levels.append((n, grams))
    budget_bits = (BUDGET - math.ceil(len(shared) / PARTITIONS)) * 8 - 8
    p = dict(nd4=nd4, d4=d4, stop=stop, levels=levels, budget_bits=budget_bits,
             sorted_levels=[(np.sort(g), np.argsort(g, kind='stable')) for _, g in levels],
             d4map={int(c): 1 + i for i, c in enumerate(d4.tolist())}, stopset=frozenset(stop.tolist()), var={})
    _PARSED[shared] = p
    return p


def _variant(p, hdr):
    v = p['var'].get(hdr)
    if v is not None:
        return v
    nd4, levels = p['nd4'], p['levels']
    mb = MENU[hdr >> 2]
    k = (hdr & 3) + 1
    base = 1 + nd4 + mb  # resolved index 0 is an always-true sentinel
    # index maps: code -> resolved index, per length
    d4map = p['d4map']
    stopset = p['stopset']
    maps = {4: None}
    offs = []
    start = base
    for n, grams in levels:
        maps[n] = {int(c): start + j for j, c in enumerate(grams.tolist())}
        offs.append(start)
        start += len(grams)

    def ref4(code):
        r = d4map.get(code)
        if r is not None:
            return (r,)
        if code in stopset:
            return ()
        h = (((code * M1) + (4 * M2 & MASK)) & MASK) >> 32
        out = [1 + nd4 + ((h * mb) >> 32)]
        for j in range(1, k):
            h = ((h * M2 + j) & MASK) >> 32
            out.append(1 + nd4 + ((h * mb) >> 32))
        return tuple(out)

    # refs of each level gram to lower resolved indices
    refs = []
    for li, (n, grams) in enumerate(levels):
        rows = []
        lower = [m for m in sorted(maps) if m < n and m != 4]
        for c in grams.tolist():
            b = c.to_bytes(8, 'little')[:n]
            r = [x for i in range(n - 3) for x in ref4(int.from_bytes(b[i:i + 4], 'little'))]
            for m in lower:
                mm = maps[m]
                for i in range(n - m + 1):
                    x = mm.get(int.from_bytes(b[i:i + m], 'little'))
                    if x is not None:
                        r.append(x)
            rows.append(r)
        w = max((len(r) for r in rows), default=1)
        arr = np.zeros((len(rows), w), np.int64)
        for j, r in enumerate(rows):
            arr[j, :len(r)] = r
        refs.append(arr)
    v = dict(mb=mb, k=k, maps=maps, ref4=ref4, refs=refs, qc={})
    p['var'][hdr] = v
    return v


def _resolve(p, v, stream, pos, present_fn=None):
    """Extend the resolved array level by level. stream: bool array of summary bits; returns resolved, stored bits."""
    res = np.concatenate([[True], stream[:p['nd4'] + v['mb']]])
    out = []
    for li, (n, grams) in enumerate(p['levels']):
        elig = res[v['refs'][li]].all(1)
        ne = int(elig.sum())
        vals = np.zeros(len(grams), bool)
        if present_fn is not None:
            pr = present_fn(li)
            bits = pr[elig]
            out.append(bits)
            vals[elig] = bits
        else:
            bits = stream[pos:pos + ne]
            if len(bits) < ne:
                bits = np.concatenate([bits, np.ones(ne - len(bits), bool)])
            vals[elig] = bits
        pos += ne
        res = np.concatenate([res, vals])
    return res, out


def _member(sorted_arr, x):
    if not len(sorted_arr):
        return np.zeros(len(x), bool), np.zeros(len(x), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x, at


def build(text: bytes, shared: bytes) -> bytes:
    p = _parse(shared)
    arr = np.frombuffer(text, np.uint8)
    c4 = np.unique(_codes(arr, 4)).astype(np.uint32)
    d4bits = np.zeros(p['nd4'], bool)
    ind, at = _member(p['d4'], c4)
    d4bits[at[ind]] = True
    rest = c4[~ind]
    ins, _ = _member(p['stop'], rest)
    rest = rest[~ins].astype(np.uint64)
    nr = max(len(rest), 1)
    x = REAL / (OVER * nr)
    pl = int(x); th = min(x - pl, 1.0)
    eps = 0.5 ** pl * (1 - th / 2)
    want = -nr / math.log(max(1 - eps, 1e-9))
    mi = int(np.argmin([abs(m_ - want) for m_ in MENU]))
    mb = MENU[mi]
    k = int(min(KMAX, max(1, round(math.log(2) * mb / max(len(rest), 1)))))
    hdr = mi * 4 + k - 1
    assert hdr < 65536
    v = _variant(p, hdr)
    bloom = np.zeros(mb, bool)
    with np.errstate(over='ignore'):
        h = (rest * U(M1) + U(4 * M2 & MASK)) >> U(32)
        for j in range(k):
            if j:
                h = (h * U(M2) + U(j)) >> U(32)
            bloom[(h * U(mb) >> U(32)).astype(np.int64)] = True
    pres = []
    for li, (n, grams) in enumerate(p['levels']):
        cn = np.unique(_codes(arr, n))
        sg, order = p['sorted_levels'][li]
        ok, at = _member(sg, cn)
        pr = np.zeros(len(grams), bool)
        pr[order[at[ok]]] = True
        pres.append(pr)
    stream = np.concatenate([d4bits, bloom])
    _, out = _resolve(p, v, stream, 0, lambda li: pres[li])
    lv = np.concatenate(out) if out else np.zeros(0, bool)
    lv = lv[:p['budget_bits'] - p['nd4'] - REAL]
    allbits = np.concatenate([stream, lv])
    return hdr.to_bytes(2, 'little') + np.packbits(allbits, bitorder='little').tobytes()


_DEC = {}
_QC = {}


def _decode(summary, p, v):
    stream = np.unpackbits(np.frombuffer(summary, np.uint8)[2:], bitorder='little').astype(bool)
    res, _ = _resolve(p, v, stream, p['nd4'] + v['mb'])
    return np.packbits(res, bitorder='little').tobytes()


def _checks(query, v):
    cs = set()
    ref4 = v['ref4']
    for i in range(len(query) - 3):
        cs.update(ref4(int.from_bytes(query[i:i + 4], 'little')))
    for n, mp in v['maps'].items():
        if mp is None:
            continue
        for i in range(len(query) - n + 1):
            r = mp.get(int.from_bytes(query[i:i + n], 'little'))
            if r is not None:
                cs.add(r)
    return tuple((r >> 3, 1 << (r & 7)) for r in sorted(cs))


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    p = _PARSED.get(shared)
    if p is None:
        p = _parse(shared)
        _DEC.clear(); _QC.clear()
    v = _variant(p, summary[0] | (summary[1] << 8))
    qc = v['qc']
    checks = qc.get(query)
    if checks is None:
        checks = _checks(query, v)
        if len(qc) > 100000:
            qc.clear()
        qc[query] = checks
    if not checks:
        return True
    dec = _DEC.get(summary)
    if dec is None:
        dec = _decode(summary, p, v)
        if len(_DEC) > 20000:
            _DEC.clear()
        _DEC[summary] = dec
    for i, m in checks:
        if not dec[i] & m:
            return False
    return True
