"""Partition summary: exact bits for frequent 4-grams, a ribbon filter for the other 4-grams, and
conditional exact bits for frequent longer grams (stored only where the lower levels say "maybe")."""
import math
import numpy as np

PARTITIONS = 9423
BUDGET = 6250
HI = 0.9                 # 4-grams at least this common are ignored
LO4 = 0.25               # 4-grams at least this common get an exact bit
RIBBON_BITS = 22000      # total ribbon area, split into PLANES equal planes
PLANES = 2
OVER = 1.05              # ribbon rows per key
LEVELS = ((6, 0.15, 1.0),)  # (n, df_lo, df_hi): conditional exact bits for these grams
SAMPLE = 4
R6_BITS = 6000
R6_PLANES = 1
HDR = 6
M1 = 0x9E3779B97F4A7C15
M2 = 0xC2B2AE3D27D4EB4F
M3 = 0xD6E8FEB86659FD93
M4 = 0xA0761D6478BD642F
SALT6 = 0xE7037ED1A0B428DB
MASK = (1 << 64) - 1
MASK63 = (1 << 63) - 1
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


# ---------------------------------------------------------------- training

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
    stop = np.sort(u[f >= HI]).astype('<u4')
    parts = [np.array([len(d4), len(stop), len(LEVELS)], '<u4').tobytes(), d4.tobytes(), stop.tobytes()]
    for n, lo, hi in LEVELS:
        u, f = stats[n]
        m = (f >= lo) & (f < hi)
        g = u[m][np.argsort(-f[m], kind='stable')].astype('<u8')
        parts.append(np.array([n, len(g)], '<u4').tobytes())
        parts.append(g.tobytes())
    return b''.join(parts)


# ---------------------------------------------------------------- ribbon hashing

def _rh_np(codes, salt=M4):
    """codes (uint64 array of gram codes) -> 64-bit hashes."""
    with np.errstate(over='ignore'):
        h = codes * U(M1) + U(salt)
        h ^= h >> U(29)
        h *= U(M2)
        h ^= h >> U(32)
    return h


def _rh(code, salt=M4):
    h = (code * M1 + salt) & MASK
    h ^= h >> 29
    h = (h * M2) & MASK
    h ^= h >> 32
    return h


def _plane_np(h, j):
    """start fraction (32 bit), coefficient (64 bit, odd), fingerprint bit for plane j."""
    with np.errstate(over='ignore'):
        x = h * U((M3 + 2 * j) & MASK)
        x ^= x >> U(31)
        c = (x * U(M2)) | U(1)
        st = x >> U(32)
        f = (x >> U(7)) & U(1)
    return st, c, f


def _plane(h, j):
    x = (h * ((M3 + 2 * j) & MASK)) & MASK
    x ^= x >> 31
    c = ((x * M2) & MASK) | 1
    return x >> 32, c, (x >> 7) & 1


def _covers_np(sel, j, th):
    return ((sel - j * th) & 0xFFFF) < th if th < 65536 else np.ones(len(sel), bool)


def _solve(starts, coeffs, fps, m):
    rowc = [0] * m
    rowr = [0] * m
    for s, c, f in zip(starts, coeffs, fps):
        while True:
            rc = rowc[s]
            if rc == 0:
                rowc[s] = c
                rowr[s] = f
                break
            c ^= rc
            f ^= rowr[s]
            if c == 0:
                if f:
                    return None
                break
            t = (c & -c).bit_length() - 1
            c >>= t
            s += t
    x = bytearray(m)
    W = 0
    for i in range(m - 1, -1, -1):
        c = rowc[i]
        b = (rowr[i] ^ ((c >> 1) & W).bit_count()) & 1 if c else 0
        x[i] = b
        W = ((W << 1) | b) & MASK63
    return np.frombuffer(bytes(x), np.uint8).astype(bool)


def _plane_size():
    return RIBBON_BITS // PLANES


def _build_ribbon(keys, m=None, nplanes=None, salt=M4):
    """keys: uint64 codes. Returns (theta, list of plane bool arrays)."""
    m = m or _plane_size()
    PLANES = nplanes or globals()['PLANES']
    n = len(keys)
    h = _rh_np(keys, salt)
    sel = (h & U(0xFFFF)).astype(np.int64)
    th = 65536 if n == 0 else min(65536, int(65536 * (m - 64) / (OVER * n)))
    planes_data = [_plane_np(h, j) for j in range(PLANES)]
    while True:
        planes = []
        ok = True
        for j in range(PLANES):
            cov = _covers_np(sel, j, th)
            st, c, f = planes_data[j]
            starts = ((st[cov] * U(m - 63)) >> U(32)).astype(np.int64)
            x = _solve(starts.tolist(), c[cov].tolist(), f[cov].astype(np.int64).tolist(), m)
            if x is None:
                ok = False
                break
            planes.append(x)
        if ok:
            return th, planes
        th = int(th * 0.97)


# ---------------------------------------------------------------- shared parsing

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
    budget_bits = (BUDGET - math.ceil(len(shared) / PARTITIONS) - HDR) * 8
    d4map = {int(c): 1 + i for i, c in enumerate(d4.tolist())}
    stopset = frozenset(stop.tolist())
    # resolved layout: [sentinel][d4 bits][ribbon keys K][level grams...]
    kmap = {}
    klist = []
    maps = {}
    start = 1 + nd4
    rows_all = []
    for n, grams in levels:
        rows = []
        for c in grams.tolist():
            b = c.to_bytes(8, 'little')[:n]
            r = []
            for i in range(n - 3):
                g = int.from_bytes(b[i:i + 4], 'little')
                x = d4map.get(g)
                if x is not None:
                    r.append(x)
                elif g not in stopset:
                    x = kmap.get(g)
                    if x is None:
                        x = kmap[g] = len(klist)
                        klist.append(g)
                    r.append(-1 - x)  # placeholder for ribbon key
            for m_, mp in maps.items():
                for i in range(n - m_ + 1):
                    x = mp.get(int.from_bytes(b[i:i + m_], 'little'))
                    if x is not None:
                        r.append(x)
            rows.append(r)
        rows_all.append(rows)
        maps[n] = {}  # filled below once offsets are known
    nk = len(klist)
    kbase = 1 + nd4
    start = kbase + nk
    offs = []
    for (n, grams), rows in zip(levels, rows_all):
        offs.append(start)
        maps[n] = {int(c): start + j for j, c in enumerate(grams.tolist())}
        start += len(grams)
    # level refs computed before maps were filled only reference lower levels: recompute those
    refs = []
    done_maps = {}
    for li, ((n, grams), rows) in enumerate(zip(levels, rows_all)):
        full = []
        for c, r in zip(grams.tolist(), rows):
            rr = [x if x >= 0 else kbase + (-1 - x) for x in r]
            b = c.to_bytes(8, 'little')[:n]
            for m_, mp in done_maps.items():
                for i in range(n - m_ + 1):
                    x = mp.get(int.from_bytes(b[i:i + m_], 'little'))
                    if x is not None:
                        rr.append(x)
            full.append(rr)
        w = max((len(r) for r in full), default=1) or 1
        arr = np.zeros((len(full), w), np.int64)
        for j, r in enumerate(full):
            arr[j, :len(r)] = r
        refs.append(arr)
        done_maps[n] = maps[n]
    kcodes = np.array(klist, np.uint64)
    kh = _rh_np(kcodes)
    m = _plane_size()
    kpl = []
    for j in range(PLANES):
        st, c, f = _plane_np(kh, j)
        kpl.append((((st * U(m - 63)) >> U(32)).astype(np.int64) + j * m, c, f))
    p = dict(lvidx={n: i for i, (n, _) in enumerate(levels)}, nd4=nd4, d4=d4, stop=stop, levels=levels, budget_bits=budget_bits, d4map=d4map,
             stopset=stopset, maps=maps, refs=refs, nk=nk, ksel=(kh & U(0xFFFF)).astype(np.int64), kpl=kpl,
             sorted_levels=[(np.sort(g), np.argsort(g, kind='stable')) for _, g in levels])
    _PARSED[shared] = p
    return p


def _member(sorted_arr, x):
    if not len(sorted_arr):
        return np.zeros(len(x), bool), np.zeros(len(x), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x, at


def _ribbon_eval(p, rb, th):
    """For each ribbon-referenced key: may it be present? rb: uint8 array of the ribbon area (+ padding)."""
    res = np.ones(p['nk'], bool)
    if p['nk'] == 0:
        return res
    sel = p['ksel']
    for j in range(PLANES):
        cov = _covers_np(sel, j, th)
        pos, c, f = p['kpl'][j]
        pos = pos[cov]
        a = pos >> 3
        sh = (pos & 7).astype(np.uint64)
        lo = np.zeros(len(pos), np.uint64)
        for t in range(8):
            lo |= rb[a + t].astype(np.uint64) << U(8 * t)
        hi = rb[a + 8].astype(np.uint64)
        win = (lo >> sh) | ((hi << (U(63) - sh)) << U(1))
        v = win & c[cov]
        for s in (32, 16, 8, 4, 2, 1):
            v ^= v >> U(s)
        ok = (v & U(1)) == f[cov]
        sub = res[cov]
        res[cov] = sub & ok
    return res


def _resolve(p, base, kres, stream, pos, present=None):
    res = np.concatenate([[True], base, kres])
    out = []
    for li, (n, grams) in enumerate(p['levels']):
        elig = res[p['refs'][li]].all(1)
        ne = int(elig.sum())
        vals = np.zeros(len(grams), bool)
        if present is not None:
            bits = present[li][elig]
            out.append(bits)
        else:
            bits = stream[pos:pos + ne]
            if len(bits) < ne:
                bits = np.concatenate([bits, np.ones(ne - len(bits), bool)])
        vals[elig] = bits
        pos += ne
        res = np.concatenate([res, vals])
    return res, out


# ---------------------------------------------------------------- build

def build(text: bytes, shared: bytes) -> bytes:
    p = _parse(shared)
    arr = np.frombuffer(text, np.uint8)
    c4 = np.unique(_codes(arr, 4)).astype(np.uint32)
    d4bits = np.zeros(p['nd4'], bool)
    ind, at = _member(p['d4'], c4)
    d4bits[at[ind]] = True
    rest = c4[~ind]
    ins, _ = _member(p['stop'], rest)
    keys = rest[~ins].astype(np.uint64)
    th, planes = _build_ribbon(keys)
    rib = np.concatenate(planes)
    rb = np.concatenate([np.packbits(rib, bitorder='little'), np.zeros(16, np.uint8)])
    kres = _ribbon_eval(p, rb, th)
    pres = []
    for li, (n, grams) in enumerate(p['levels']):
        cn = np.unique(_codes(arr, n))
        sg, order = p['sorted_levels'][li]
        ok, at = _member(sg, cn)
        pr = np.zeros(len(grams), bool)
        pr[order[at[ok]]] = True
        pres.append(pr)
    _, out = _resolve(p, d4bits, kres, None, 0, pres)
    lv = np.concatenate(out) if out else np.zeros(0, bool)
    th6, planes6 = 0, []
    if R6_BITS:
        c6 = np.unique(_codes(arr, 6))
        ok = np.ones(len(c6), bool)
        common4 = np.concatenate([p['d4'], p['stop']]); common4.sort()
        for i in range(3):
            ok &= _member(common4, ((c6 >> U(8 * i)) & U(0xFFFFFFFF)).astype(np.uint32))[0]
        if 6 in p['lvidx']:
            sg = p['sorted_levels'][p['lvidx'][6]][0]
            ok &= ~_member(sg, c6)[0]
        th6, planes6 = _build_ribbon(c6[ok], R6_BITS // R6_PLANES, R6_PLANES, SALT6)
    rib6 = np.concatenate(planes6) if planes6 else np.zeros(0, bool)
    room = p['budget_bits'] - p['nd4'] - len(rib) - len(rib6)
    allbits = np.concatenate([d4bits, rib, rib6, lv[:max(room, 0)]])
    return th.to_bytes(3, 'little') + th6.to_bytes(3, 'little') + np.packbits(allbits, bitorder='little').tobytes()


# ---------------------------------------------------------------- query

_DEC = {}
_QC = {}


def _decode(summary, p):
    th = int.from_bytes(summary[:3], 'little')
    raw = np.frombuffer(summary, np.uint8)[HDR:]
    stream = np.unpackbits(raw, bitorder='little').astype(bool)
    nd4 = p['nd4']
    rbits = PLANES * _plane_size()
    rib = stream[nd4:nd4 + rbits]
    rb = np.concatenate([np.packbits(rib, bitorder='little'), np.zeros(16, np.uint8)])
    kres = _ribbon_eval(p, rb, th)
    res, _ = _resolve(p, stream[:nd4], kres, stream, nd4 + rbits + R6_BITS // R6_PLANES * R6_PLANES * (R6_BITS > 0))
    return np.packbits(res, bitorder='little').tobytes()


def _checks(query, p):
    """(resolved-bit checks, ribbon key hashes)"""
    cs = set()
    rk = []
    rk6 = []
    d4map, stopset = p['d4map'], p['stopset']
    for i in range(len(query) - 3):
        g = int.from_bytes(query[i:i + 4], 'little')
        x = d4map.get(g)
        if x is not None:
            cs.add(x)
        elif g not in stopset:
            rk.append(g)
    r6 = []
    for n, mp in p['maps'].items():
        for i in range(len(query) - n + 1):
            x = mp.get(int.from_bytes(query[i:i + n], 'little'))
            if x is not None:
                cs.add(x)
    if R6_BITS:
        mp6 = p['maps'].get(6, {})
        for i in range(len(query) - 5):
            g = int.from_bytes(query[i:i + 6], 'little')
            if g in mp6:
                continue
            if all((int.from_bytes(query[i + t:i + t + 4], 'little') in d4map) or
                   (int.from_bytes(query[i + t:i + t + 4], 'little') in stopset) for t in range(3)):
                r6.append(g)
    m6 = R6_BITS // R6_PLANES
    base6 = HDR * 8 + p['nd4'] + PLANES * _plane_size()
    for g in dict.fromkeys(r6):
        h = _rh(g, SALT6)
        sel = h & 0xFFFF
        per = []
        for j in range(R6_PLANES):
            st, c, f = _plane(h, j)
            pos = base6 + j * m6 + ((st * (m6 - 63)) >> 32)
            per.append((j, pos >> 3, pos & 7, c, f))
        r6c = (sel, tuple(per))
        rk6.append(r6c)
    m = _plane_size()
    base = HDR * 8 + p['nd4']
    rchecks = []
    for g in dict.fromkeys(rk):
        h = _rh(g)
        sel = h & 0xFFFF
        per = []
        for j in range(PLANES):
            st, c, f = _plane(h, j)
            pos = base + j * m + ((st * (m - 63)) >> 32)
            per.append((j, pos >> 3, pos & 7, c, f))
        rchecks.append((sel, tuple(per)))
    return tuple((r >> 3, 1 << (r & 7)) for r in sorted(cs)), tuple(rchecks), tuple(rk6)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    p = _PARSED.get(shared)
    if p is None:
        p = _parse(shared)
        _DEC.clear()
        _QC.clear()
    qc = _QC.get(query)
    if qc is None:
        qc = _checks(query, p)
        if len(_QC) > 100000:
            _QC.clear()
        _QC[query] = qc
    checks, rchecks, r6checks = qc
    if r6checks:
        th = summary[3] | (summary[4] << 8) | (summary[5] << 16)
        for sel, per in r6checks:
            for j, a, sh, c, f in per:
                if th < 65536 and ((sel - j * th) & 0xFFFF) >= th:
                    continue
                win = int.from_bytes(summary[a:a + 9], 'little') >> sh
                if ((win & c).bit_count() & 1) != f:
                    return False
    if rchecks:
        th = summary[0] | (summary[1] << 8) | (summary[2] << 16)
        for sel, per in rchecks:
            for j, a, sh, c, f in per:
                if th < 65536 and ((sel - j * th) & 0xFFFF) >= th:
                    continue
                win = int.from_bytes(summary[a:a + 9], 'little') >> sh
                if ((win & c).bit_count() & 1) != f:
                    return False
    if not checks:
        return True
    dec = _DEC.get(summary)
    if dec is None:
        dec = _decode(summary, p)
        if len(_DEC) > 20000:
            _DEC.clear()
        _DEC[summary] = dec
    for i, m in checks:
        if not dec[i] & m:
            return False
    return True
